//! A database url's query: the keys this crate reads, and the pairs a url wrote.

#[cfg(test)]
use url::Url;
use url::form_urlencoded;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum ChannelBinding {
    Disable,
    Prefer,
    Require,
}

/// Every query key the pool or libpq reads, spelled in snake case. A key is named through its variant, so an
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
    Sslcert,
    Sslrootcert,
    Sslcrl,
    Sslcrldir,
    Sslsni,
    SslMinProtocolVersion,
    SslMaxProtocolVersion,
    Sslcompression,
    Sslnegotiation,
    Requirepeer,
    Sslcertmode,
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
    pub(crate) const fn spells_tls(self) -> bool {
        matches!(
            self,
            Self::Sslmode | Self::Sslaccept | Self::Sslcert | Self::Sslrootcert
        )
    }

    /// Whether libpq reads the key. It refuses a url that carries any other, so a url for a libpq client
    /// keeps only these.
    pub(crate) const fn read_by_libpq(self) -> bool {
        match self {
            Self::Host
            | Self::Sslmode
            | Self::Sslcert
            | Self::Sslrootcert
            | Self::Sslkey
            | Self::Sslcrl
            | Self::Sslcrldir
            | Self::Sslsni
            | Self::SslMinProtocolVersion
            | Self::SslMaxProtocolVersion
            | Self::Sslcompression
            | Self::Sslnegotiation
            | Self::Requirepeer
            | Self::Sslcertmode
            | Self::Sslpassword
            | Self::ConnectTimeout
            | Self::ApplicationName
            | Self::Options
            | Self::ClientEncoding
            | Self::Service
            | Self::Gssencmode
            | Self::Krbsrvname
            | Self::TargetSessionAttrs
            | Self::ChannelBinding => true,
            Self::Schema
            | Self::Sslaccept
            | Self::Sslidentity
            | Self::ConnectionLimit
            | Self::PoolTimeout
            | Self::SocketTimeout
            | Self::MaxIdleConnectionLifetime
            | Self::Pgbouncer
            | Self::StatementCacheSize => false,
        }
    }
}

/// The pairs of a url's query, as written. A value may be a secret such as `sslpassword`.
#[derive(Clone, Default, PartialEq, Eq, veil::Redact)]
pub(crate) struct Query(#[redact(with = "[REDACTED]")] Vec<(String, String)>);

impl Query {
    #[cfg(test)]
    pub(crate) fn from_url(url: &Url) -> Self {
        Self(url.query_pairs().into_owned().collect())
    }

    /// The query between a url's `?` and `#`.
    pub(crate) fn parse(query: &str) -> Self {
        Self(
            form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect(),
        )
    }

    /// Every pair as written, empty values included.
    pub(crate) fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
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

    pub(crate) fn last(&self, key: Key) -> Option<&str> {
        let wanted: &'static str = key.into();
        self.0
            .iter()
            .rev()
            .find(|(name, _)| name == wanted)
            .map(|(_, value)| value.as_str())
    }

    pub(crate) fn ssl_mode(&self) -> SslModeText {
        let text = self.get(Key::Sslmode);
        text.map_or(SslModeText::Prefer, |text| {
            text.parse().unwrap_or(SslModeText::Unknown)
        })
    }
}

impl FromIterator<(Key, String)> for Query {
    fn from_iter<I: IntoIterator<Item = (Key, String)>>(pairs: I) -> Self {
        Self(
            pairs
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use url::Url;

    use super::{Key, Query, SslModeText};

    fn query(text: &str) -> Query {
        Query::from_url(&Url::parse(&format!("postgresql://u@db/proxy{text}")).unwrap())
    }

    #[rstest]
    #[case::the_last_value_wins("?schema=a&schema=b", Some("b"))]
    #[case::an_empty_value_is_unset("?schema=", None)]
    #[case::an_empty_value_does_not_hide_an_earlier_one("?schema=a&schema=", Some("a"))]
    #[case::a_value_is_percent_decoded("?schema=a%20b", Some("a b"))]
    #[case::another_key_is_not_read("?schemas=a", None)]
    fn a_key_reads_as_its_last_value_that_is_not_empty(
        #[case] text: &str,
        #[case] schema: Option<&str>,
    ) {
        assert_eq!(query(text).get(Key::Schema), schema);
    }

    #[rstest]
    #[case::unset("", SslModeText::Prefer)]
    #[case::a_libpq_mode("?sslmode=verify-ca", SslModeText::VerifyCa)]
    #[case::a_mode_no_dialect_knows("?sslmode=allow", SslModeText::Unknown)]
    #[case::a_mode_in_another_case("?sslmode=REQUIRE", SslModeText::Unknown)]
    fn the_ssl_mode_is_read_from_its_text(#[case] text: &str, #[case] mode: SslModeText) {
        assert_eq!(query(text).ssl_mode(), mode);
    }

    #[rstest]
    #[case::a_client_key_passphrase("sslpassword")]
    #[case::a_key_the_crate_does_not_read("password")]
    #[case::a_key_the_crate_reads("options")]
    fn debug_output_never_shows_a_value(#[case] name: &str) {
        let shown = format!("{:?}", query(&format!("?{name}=credential-value")));

        assert!(!shown.contains("credential-value"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");
    }

    #[rstest]
    #[case::one_word(Key::Schema, "schema")]
    #[case::several_words(Key::MaxIdleConnectionLifetime, "max_idle_connection_lifetime")]
    fn a_key_built_by_name_is_read_back_by_name(#[case] key: Key, #[case] name: &str) {
        let built: Query = [(key, "value".to_owned())].into_iter().collect();

        assert_eq!(built.get(key), Some("value"));
        assert_eq!(built, query(&format!("?{name}=value")));
    }
}
