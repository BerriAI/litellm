//! A database url's query: the keys this crate reads, and the pairs a url wrote.

use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use url::form_urlencoded;

/// Every byte RFC 3986 does not call unreserved. The `url` crate and libpq both percent-decode a query, libpq
/// also percent-decodes credentials, and it reads `+` as itself, so this set is safe for every reader.
const NOT_UNRESERVED: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~');

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
#[strum(serialize_all = "kebab-case")]
pub(crate) enum SslModeText {
    Disable,
    Prefer,
    Require,
    VerifyCa,
    VerifyFull,
    Unknown,
}

/// Every query key this crate reads, spelled in snake case. A key is named through its variant, so an
/// error or an ignored setting names it the way the url does.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::Display, strum::EnumString, strum::IntoStaticStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum Key {
    Host,
    Schema,
    Sslmode,
    Sslaccept,
    LibpqSslmode,
    Sslcert,
    Sslrootcert,
    Sslkey,
    Sslpassword,
    Sslidentity,
    ConnectionLimit,
    PoolTimeout,
    ConnectTimeout,
    SocketTimeout,
    MaxIdleConnectionLifetime,
    Pgbouncer,
    StatementCacheSize,
    ApplicationName,
    Options,
    ClientEncoding,
    Service,
    Gssencmode,
    Krbsrvname,
    TargetSessionAttrs,
    ChannelBinding,
}

impl Key {
    /// libpq refuses a url with a key it does not know, so its url keeps only these.
    // FIXME: psycopg skips `channel_binding` and `requirepeer`, checks the operator asked for, so give them to libpq
    pub(crate) const fn read_by_libpq(self) -> bool {
        match self {
            Self::Host
            | Self::Sslmode
            | Self::Sslcert
            | Self::Sslrootcert
            | Self::Sslkey
            | Self::Sslpassword
            | Self::Gssencmode
            | Self::ConnectTimeout
            | Self::ApplicationName
            | Self::Options
            | Self::ClientEncoding
            | Self::Service
            | Self::Krbsrvname
            | Self::TargetSessionAttrs => true,
            Self::ChannelBinding
            | Self::Sslaccept
            | Self::LibpqSslmode
            | Self::Sslidentity
            | Self::Schema
            | Self::ConnectionLimit
            | Self::PoolTimeout
            | Self::SocketTimeout
            | Self::MaxIdleConnectionLifetime
            | Self::StatementCacheSize
            | Self::Pgbouncer => false,
        }
    }
}

impl Key {
    /// Whether the pooled url keeps the key. The hop to Postgres is PgBouncer's, which carries its TLS and
    /// `options` in the ini, and the listener speaks plain TCP, so Prisma must not read them. The planner
    /// writes `pgbouncer` itself.
    // FIXME: `host`, `sslkey` and `requirepeer` describe that hop too, and Prisma dials `host` past PgBouncer
    pub(crate) const fn kept_on_pooled_url(self) -> bool {
        match self {
            Self::Sslmode
            | Self::Sslcert
            | Self::Sslaccept
            | Self::Sslidentity
            | Self::Sslpassword
            | Self::ChannelBinding
            | Self::Gssencmode
            | Self::LibpqSslmode
            | Self::Options
            | Self::Pgbouncer => false,
            Self::Host
            | Self::Sslrootcert
            | Self::Sslkey
            | Self::Schema
            | Self::ConnectionLimit
            | Self::PoolTimeout
            | Self::SocketTimeout
            | Self::MaxIdleConnectionLifetime
            | Self::StatementCacheSize
            | Self::ConnectTimeout
            | Self::ApplicationName
            | Self::ClientEncoding
            | Self::Service
            | Self::Krbsrvname
            | Self::TargetSessionAttrs => true,
        }
    }
}

/// The pairs of a url's query, as written. A value may be a secret such as `sslpassword`.
#[derive(Clone, Default, PartialEq, Eq, veil::Redact)]
pub(crate) struct Query(#[redact(with = "[REDACTED]")] Vec<(String, String)>);

impl Query {
    pub(crate) fn parse(text: &str) -> Self {
        Self(
            form_urlencoded::parse(text.as_bytes())
                .into_owned()
                .collect(),
        )
    }

    /// Every pair, decoded, empty values included.
    pub(crate) fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
    }

    pub(crate) fn encoded(&self) -> String {
        self.pairs()
            .map(|(name, value)| format!("{}={}", encode(name), encode(value)))
            .collect::<Vec<_>>()
            .join("&")
    }

    /// Every key's last pair, empty or not.
    pub(crate) fn last_of_each(&self) -> impl Iterator<Item = (&str, &str)> {
        self.pairs().enumerate().filter_map(|(index, pair)| {
            let repeated = self.0[index + 1..].iter().any(|(name, _)| name == pair.0);
            (!repeated).then_some(pair)
        })
    }

    /// The last value the url gives `key`, empty or not.
    pub(crate) fn last(&self, key: Key) -> Option<&str> {
        let wanted: &'static str = key.into();
        self.0
            .iter()
            .rev()
            .find(|(name, _)| name == wanted)
            .map(|(_, value)| value.as_str())
    }

    /// The last value the url gives `key` that is not empty.
    pub(crate) fn get(&self, key: Key) -> Option<&str> {
        let wanted: &'static str = key.into();
        self.0
            .iter()
            .rev()
            .find(|(name, value)| name == wanted && !value.is_empty())
            .map(|(_, value)| value.as_str())
    }

    pub(crate) fn ssl_mode(&self) -> SslModeText {
        let text = self.get(Key::LibpqSslmode).or(self.get(Key::Sslmode));
        text.map_or(SslModeText::Prefer, |text| {
            text.parse().unwrap_or(SslModeText::Unknown)
        })
    }
}

pub(crate) fn encode(text: &str) -> String {
    utf8_percent_encode(text, NOT_UNRESERVED).to_string()
}

impl<Name: ToString> FromIterator<(Name, String)> for Query {
    fn from_iter<I: IntoIterator<Item = (Name, String)>>(pairs: I) -> Self {
        Self(
            pairs
                .into_iter()
                .map(|(name, value)| (name.to_string(), value))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{Key, Query, SslModeText};

    #[rstest]
    #[case::the_last_value_wins("schema=a&schema=b", Some("b"))]
    #[case::an_empty_value_is_unset("schema=", None)]
    #[case::an_empty_value_does_not_hide_an_earlier_one("schema=a&schema=", Some("a"))]
    #[case::a_value_is_percent_decoded("schema=a%20b", Some("a b"))]
    #[case::another_key_is_not_read("schemas=a", None)]
    fn a_key_reads_as_its_last_value_that_is_not_empty(
        #[case] text: &str,
        #[case] schema: Option<&str>,
    ) {
        assert_eq!(Query::parse(text).get(Key::Schema), schema);
    }

    #[rstest]
    #[case::unset("", SslModeText::Prefer)]
    #[case::a_libpq_mode("sslmode=verify-ca", SslModeText::VerifyCa)]
    #[case::a_mode_no_dialect_knows("sslmode=allow", SslModeText::Unknown)]
    #[case::a_mode_in_another_case("sslmode=REQUIRE", SslModeText::Unknown)]
    #[case::the_marker_wins_over_the_mode(
        "sslmode=require&libpq_sslmode=verify-ca",
        SslModeText::VerifyCa
    )]
    fn the_ssl_mode_is_read_from_its_text(#[case] text: &str, #[case] mode: SslModeText) {
        assert_eq!(Query::parse(text).ssl_mode(), mode);
    }

    #[rstest]
    #[case::a_client_key_passphrase("sslpassword")]
    #[case::a_key_the_crate_does_not_read("password")]
    #[case::a_key_the_crate_reads("options")]
    fn debug_output_never_shows_a_value(#[case] name: &str) {
        let shown = format!("{:?}", Query::parse(&format!("{name}=credential-value")));

        assert!(!shown.contains("credential-value"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");
    }

    #[rstest]
    #[case::one_word(Key::Schema, "schema")]
    #[case::several_words(Key::MaxIdleConnectionLifetime, "max_idle_connection_lifetime")]
    fn a_key_built_by_name_is_read_back_by_name(#[case] key: Key, #[case] name: &str) {
        let built: Query = [(key, "value".to_owned())].into_iter().collect();

        assert_eq!(built.get(key), Some("value"));
        assert_eq!(built, Query::parse(&format!("{name}=value")));
    }
}
