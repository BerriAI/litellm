//! `urllib.parse.quote` over the UTF-8 bytes of a text, and `urllib.parse.urlsplit`.

use std::net::{Ipv4Addr, Ipv6Addr};

use crate::{Value, repr::repr};

/// `urllib.parse.quote(text, safe=safe)`: ASCII letters, digits and `_.-~` are never quoted,
/// the ASCII characters in `safe` are kept, and every other byte becomes `%XX`.
pub fn quote(text: &str, safe: &str) -> String {
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric()
            || matches!(byte, b'_' | b'.' | b'-' | b'~')
            || (byte.is_ascii() && safe.as_bytes().contains(&byte))
        {
            encoded.push(char::from(byte));
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

/// `urllib.parse.urlsplit(url)` over text: the scheme, the network location, the path, the
/// query and the fragment, each borrowed from `url` as written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitUrl<'a> {
    /// `scheme:` and `//netloc`, as written.
    pub origin: &'a str,
    pub scheme: &'a str,
    pub netloc: &'a str,
    pub path: &'a str,
    pub query: &'a str,
    pub fragment: &'a str,
}

fn is_scheme(text: &str) -> bool {
    text.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
}

/// `urllib.parse.urlsplit(url)`.
pub fn urlsplit(url: &str) -> SplitUrl<'_> {
    let (before_fragment, fragment) = url.split_once('#').unwrap_or((url, ""));
    let (before_query, query) = before_fragment
        .split_once('?')
        .unwrap_or((before_fragment, ""));
    let (scheme, after_scheme) = match before_query.split_once(':') {
        Some((scheme, rest)) if is_scheme(scheme) => (scheme, rest),
        _ => ("", before_query),
    };
    let (netloc, path) = match after_scheme.strip_prefix("//") {
        Some(rest) => rest.split_at(rest.find('/').unwrap_or(rest.len())),
        None => ("", after_scheme),
    };
    let origin = &before_query[..before_query.len() - path.len()];
    SplitUrl {
        origin,
        scheme,
        netloc,
        path,
        query,
        fragment,
    }
}

/// The characters whose NFKC form holds one of `/?#@:`, in Unicode 16.
const NFKC_DELIMITERS: [char; 19] = [
    '\u{2047}', '\u{2048}', '\u{2049}', '\u{2100}', '\u{2101}', '\u{2105}', '\u{2106}', '\u{2a74}',
    '\u{fe13}', '\u{fe16}', '\u{fe55}', '\u{fe56}', '\u{fe5f}', '\u{fe6b}', '\u{ff03}', '\u{ff0f}',
    '\u{ff1a}', '\u{ff1f}', '\u{ff20}',
];

/// The text of the `ValueError` `urllib.parse.urlsplit(url)` raises, or `None` for a URL it splits.
pub fn urlsplit_fault(url: &str) -> Option<String> {
    let url = url
        .trim_start_matches(|character| character <= ' ')
        .replace(['\t', '\r', '\n'], "");
    let after_scheme = match url.split_once(':') {
        Some((scheme, rest)) if is_scheme(scheme) => rest,
        _ => url.as_str(),
    };
    let rest = after_scheme.strip_prefix("//")?;
    let netloc = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
    if netloc.contains('[') || netloc.contains(']') {
        let authority = netloc.rsplit_once('@').map_or(netloc, |(_, host)| host);
        if let Some(fault) = bracketed_host_fault(netloc, authority) {
            return Some(fault);
        }
    }
    netloc
        .contains(NFKC_DELIMITERS)
        .then(|| format!("netloc '{netloc}' contains invalid characters under NFKC normalization"))
}

fn bracketed_host_fault(netloc: &str, authority: &str) -> Option<String> {
    const INVALID: &str = "Invalid IPv6 URL";
    if !(netloc.contains('[') && netloc.contains(']')) {
        return Some(INVALID.into());
    }
    let host = match authority.split_once('[') {
        Some((before, bracketed)) => {
            let (host, port) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            if !before.is_empty() || !(port.is_empty() || port.starts_with(':')) {
                return Some(INVALID.into());
            }
            host
        }
        None => authority
            .split_once(':')
            .map_or(authority, |(host, _)| host),
    };
    if let Some(future) = host.strip_prefix(['v', 'V']) {
        let valid = future.split_once('.').is_some_and(|(version, address)| {
            !version.is_empty()
                && version.bytes().all(|byte| byte.is_ascii_hexdigit())
                && !address.is_empty()
        });
        return (!valid).then(|| "IPvFuture address is invalid".into());
    }
    if host.parse::<Ipv4Addr>().is_ok() {
        return Some("An IPv4 address cannot be in brackets".into());
    }
    let (address, scope) = host
        .split_once('%')
        .map_or((host, None), |(address, scope)| (address, Some(scope)));
    let valid = address.parse::<Ipv6Addr>().is_ok()
        && scope.is_none_or(|scope| !scope.is_empty() && !scope.contains('%'));
    (!valid).then(|| {
        format!(
            "{} does not appear to be an IPv4 or IPv6 address",
            repr(&Value::Str(host.into()))
        )
    })
}

impl SplitUrl<'_> {
    /// `urlunsplit` with `path` and `query` in place of the URL's own: its scheme lowercased
    /// and an empty query or fragment dropped.
    pub fn with(&self, path: &str, query: &str) -> String {
        let mut url = format!(
            "{}{}{path}",
            self.scheme.to_ascii_lowercase(),
            &self.origin[self.scheme.len()..]
        );
        if !query.is_empty() {
            url = format!("{url}?{query}");
        }
        if !self.fragment.is_empty() {
            url = format!("{url}#{}", self.fragment);
        }
        url
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::slash_kept("a/b c", "/", "a/b%20c")]
    #[case::slash_quoted("a/b", "", "a%2Fb")]
    #[case::unreserved_kept("a_b.c-d~e", "", "a_b.c-d~e")]
    #[case::utf8_bytes("é", "/", "%C3%A9")]
    fn quote_keeps_unreserved_and_safe_characters(
        #[case] text: &str,
        #[case] safe: &str,
        #[case] expected: &str,
    ) {
        assert_eq!(quote(text, safe), expected);
    }

    #[rstest]
    #[case::full(
        "HTTPS://h:1/p/q?x=1#f",
        SplitUrl { origin: "HTTPS://h:1", scheme: "HTTPS", netloc: "h:1", path: "/p/q", query: "x=1", fragment: "f" }
    )]
    #[case::no_scheme("h/p", SplitUrl { origin: "", scheme: "", netloc: "", path: "h/p", query: "", fragment: "" })]
    #[case::scheme_only("http:", SplitUrl { origin: "http:", scheme: "http", netloc: "", path: "", query: "", fragment: "" })]
    #[case::not_a_scheme("1http://h/p", SplitUrl { origin: "", scheme: "", netloc: "", path: "1http://h/p", query: "", fragment: "" })]
    fn urlsplit_splits_as_python_does(#[case] url: &str, #[case] expected: SplitUrl<'_>) {
        assert_eq!(urlsplit(url), expected);
    }

    // Expected values are the text of CPython 3.13's ValueError
    #[rstest]
    #[case::open_bracket("http://[bad", "Invalid IPv6 URL")]
    #[case::close_bracket("http://bad]", "Invalid IPv6 URL")]
    #[case::text_before_a_bracket("http://a[::1]/", "Invalid IPv6 URL")]
    #[case::text_after_a_bracket("http://[::1]x/", "Invalid IPv6 URL")]
    #[case::blank_and_newline(" http://[b\nad?x", "Invalid IPv6 URL")]
    #[case::no_scheme("//[bad", "Invalid IPv6 URL")]
    #[case::not_an_address(
        "http://[z'z]:80/x",
        "\"z'z\" does not appear to be an IPv4 or IPv6 address"
    )]
    #[case::empty_scope(
        "http://[::1%]/",
        "'::1%' does not appear to be an IPv4 or IPv6 address"
    )]
    #[case::brackets_in_the_user(
        "http://[]@h/",
        "'h' does not appear to be an IPv4 or IPv6 address"
    )]
    #[case::ipv4("http://[1.2.3.4]/", "An IPv4 address cannot be in brackets")]
    #[case::ip_future("http://[v1]/", "IPvFuture address is invalid")]
    #[case::normalized_delimiter(
        "http://\u{2100}.com/p",
        "netloc '\u{2100}.com' contains invalid characters under NFKC normalization"
    )]
    fn urlsplit_refuses_what_python_refuses(#[case] url: &str, #[case] fault: &str) {
        assert_eq!(urlsplit_fault(url).as_deref(), Some(fault));
    }

    #[rstest]
    #[case::ipv6("http://u@[::1]:99x/")]
    #[case::scoped_ipv6("http://[fe80::1%eth0]/")]
    #[case::ip_future("http://[v1f.x]/")]
    #[case::bracket_in_the_path("http://h/[bad")]
    #[case::bracket_without_an_authority("h!t://[bad")]
    #[case::accented_host("http://caf\u{e9}.test")]
    #[case::normalized_delimiter_in_the_path("http://h/\u{ff0f}")]
    fn urlsplit_takes_what_python_takes(#[case] url: &str) {
        assert_eq!(urlsplit_fault(url), None);
    }

    #[rstest]
    #[case::new_query("HTTPS://h/p#f", "/q", "a=1", "https://h/q?a=1#f")]
    #[case::no_query("http://h/p?x", "/p", "", "http://h/p")]
    fn with_rebuilds_the_url(
        #[case] url: &str,
        #[case] path: &str,
        #[case] query: &str,
        #[case] expected: &str,
    ) {
        assert_eq!(urlsplit(url).with(path, query), expected);
    }
}
