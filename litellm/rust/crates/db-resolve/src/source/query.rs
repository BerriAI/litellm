//! A database url's query: the keys this crate reads, and the pairs a url wrote.

use url::Url;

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

/// Every query key the pool, quaint or libpq reads, spelled in snake case. A key is named through its variant, so an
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

/// Which client a TLS key belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TlsDialect {
    /// Read by libpq and by quaint, each its own way.
    Shared,
    Libpq,
    /// A TLS option only libpq reads, which neither quaint nor the pool acts on.
    LibpqOption,
    Quaint,
}

/// What a key configures. Every filter over a url's keys is derived from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Where the client connects.
    Server,
    Tls(TlsDialect),
    /// The client's own connection pool, which no server sees.
    Pool,
    /// Sent to the server or read by libpq for the connection itself.
    Session,
}

impl Key {
    /// Whether the key says which server to trust and how hard, which every writer spells its own way.
    pub(crate) const fn names_server_trust(self) -> bool {
        matches!(
            self,
            Self::Sslmode | Self::Sslaccept | Self::Sslcert | Self::Sslrootcert
        )
    }

    pub(crate) const fn class(self) -> Class {
        match self {
            Self::Host => Class::Server,
            Self::Sslmode | Self::Sslcert => Class::Tls(TlsDialect::Shared),
            Self::Sslrootcert
            | Self::Sslkey
            | Self::Sslpassword
            | Self::Gssencmode
            | Self::ChannelBinding => Class::Tls(TlsDialect::Libpq),
            Self::Sslcrl
            | Self::Sslcrldir
            | Self::Sslsni
            | Self::SslMinProtocolVersion
            | Self::SslMaxProtocolVersion
            | Self::Sslcompression
            | Self::Sslnegotiation
            | Self::Requirepeer
            | Self::Sslcertmode => Class::Tls(TlsDialect::LibpqOption),
            Self::Sslaccept | Self::Sslidentity => {
                Class::Tls(TlsDialect::Quaint)
            }
            Self::Schema
            | Self::ConnectionLimit
            | Self::PoolTimeout
            | Self::SocketTimeout
            | Self::MaxIdleConnectionLifetime
            | Self::StatementCacheSize
            | Self::Pgbouncer => Class::Pool,
            Self::ConnectTimeout
            | Self::ApplicationName
            | Self::Options
            | Self::ClientEncoding
            | Self::Service
            | Self::Krbsrvname
            | Self::TargetSessionAttrs => Class::Session,
        }
    }
}

impl Key {
    /// The pooled url keeps Prisma's own pool and session settings, while PgBouncer's ini carries the hop to
    /// Postgres. `options` becomes PgBouncer's `connect_query`, and PgBouncer's planner writes `pgbouncer`.
    pub(crate) const fn kept_on_pooled_url(self) -> bool {
        matches!(self.class(), Class::Pool | Class::Session)
            && !matches!(self, Self::Options | Self::Pgbouncer)
    }
}

impl Class {
    /// libpq refuses a url with a key it does not know, so its url keeps only these.
    pub(crate) const fn read_by_libpq(self) -> bool {
        matches!(
            self,
            Self::Server
                | Self::Tls(TlsDialect::Shared | TlsDialect::Libpq | TlsDialect::LibpqOption)
                | Self::Session
        )
    }
}

/// The pairs of a url's query, as written. A value may be a secret such as `sslpassword`.
#[derive(Clone, Default, PartialEq, Eq, veil::Redact)]
pub(crate) struct Query(#[redact(with = "[REDACTED]")] Vec<(String, String)>);

/// The `sslmode` values only libpq reads.
#[derive(strum::EnumString)]
#[strum(serialize_all = "kebab-case")]
enum LibpqOnlyMode {
    Allow,
    VerifyCa,
    VerifyFull,
}

impl Query {
    pub(crate) fn from_url(url: &Url) -> Self {
        Self(url.query_pairs().into_owned().collect())
    }

    fn keys(&self) -> impl Iterator<Item = (Key, &str)> {
        self.pairs()
            .filter_map(|(name, value)| Some((name.parse::<Key>().ok()?, value)))
    }

    /// Whether the url's TLS evidence is libpq's alone. A shared key leaves the dialect open, and a key only
    /// quaint reads closes it.
    fn libpq_dialect(&self) -> bool {
        let libpq = self.keys().any(|(key, value)| match key {
            Key::Sslrootcert | Key::Sslkey => true,
            Key::Sslmode => value.parse::<LibpqOnlyMode>().is_ok(),
            key => key.class() == Class::Tls(TlsDialect::LibpqOption),
        });
        let quaint = self
            .keys()
            .any(|(key, _)| key.class() == Class::Tls(TlsDialect::Quaint));
        libpq && !quaint
    }

    /// Whether `sslcert` is libpq's client certificate rather than Prisma's CA: `sslkey` names its key, or the
    /// url speaks only libpq and sets a TLS option only libpq reads. A verifying mode and `sslrootcert` alone
    /// also occur in Prisma urls that pin a CA, so they do not decide it.
    pub(crate) fn libpq_identity(&self) -> bool {
        let option = self.keys().any(|(key, value)| {
            !value.is_empty() && key.class() == Class::Tls(TlsDialect::LibpqOption)
        });
        self.get(Key::Sslkey).is_some()
            || (self.libpq_dialect() && self.get(Key::Sslcert).is_some() && option)
    }

    /// Every pair as written, empty values included.
    pub(crate) fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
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

    /// The last `channel_binding` the url writes that libpq knows.
    pub(crate) fn channel_binding(&self) -> Option<ChannelBinding> {
        self.keys()
            .filter(|(key, _)| *key == Key::ChannelBinding)
            .filter_map(|(_, value)| value.parse().ok())
            .last()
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

    /// `value` in place of the first `name` pair, dropping any later ones, or appended when the url has none.
    pub(crate) fn over(self, name: &str, value: &str) -> Self {
        let Some(first) = self.0.iter().position(|(written, _)| written == name) else {
            return self.under(name, value);
        };
        Self(
            self.0
                .into_iter()
                .enumerate()
                .filter_map(|(index, (written, kept))| match index == first {
                    true => Some((written, value.to_owned())),
                    false => (written != name).then_some((written, kept)),
                })
                .collect(),
        )
    }

    /// `value` appended unless the url already names `name`, even with an empty value.
    pub(crate) fn under(self, name: &str, value: &str) -> Self {
        if self.0.iter().any(|(written, _)| written == name) {
            return self;
        }
        Self(
            self.0
                .into_iter()
                .chain(std::iter::once((name.to_owned(), value.to_owned())))
                .collect(),
        )
    }

    pub(crate) fn ssl_mode(&self) -> SslModeText {
        let text = self.get(Key::Sslmode);
        text.map_or(SslModeText::Prefer, |text| {
            text.parse().unwrap_or(SslModeText::Unknown)
        })
    }
}

impl FromIterator<(String, String)> for Query {
    fn from_iter<I: IntoIterator<Item = (String, String)>>(pairs: I) -> Self {
        Self(pairs.into_iter().collect())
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

    #[rstest]
    #[case::a_shared_mode("sslmode=require&sslcert=client.pem", false)]
    #[case::a_shared_key_with_channel_binding("channel_binding=prefer&sslcert=ca.pem", false)]
    #[case::a_named_key("sslkey=client.key", true)]
    #[case::a_libpq_option_beside_a_cert("sslcrl=crl.pem&sslcert=client.pem", true)]
    #[case::a_libpq_mode_beside_a_cert_and_an_option("sslmode=allow&sslsni=1&sslcert=client.pem", true)]
    #[case::a_verifying_prisma_ca_override("sslmode=verify-full&sslrootcert=ca.pem&sslcert=ca.pem", false)]
    #[case::an_empty_option("sslsni=&sslcert=client.pem", false)]
    #[case::a_quaint_key_closes_the_dialect("sslaccept=strict&sslsni=1&sslcert=ca.pem", false)]
    #[case::sslidentity_is_quaints("sslidentity=c.p12&sslrootcert=ca.pem&sslsni=1&sslcert=c.pem", false)]
    fn sslcert_is_a_libpq_client_certificate_only_on_libpq_evidence(
        #[case] text: &str,
        #[case] identity: bool,
    ) {
        assert_eq!(query(&format!("?{text}")).libpq_identity(), identity);
    }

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
