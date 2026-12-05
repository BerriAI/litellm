use serde::Deserialize;
use url::{Url, form_urlencoded};

use crate::Error;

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

impl SslModeText {
    pub(crate) fn verifies(self) -> bool {
        matches!(self, Self::VerifyCa | Self::VerifyFull)
    }
}

/// A query parameter's name, taken from the `Params` field that reads it.
macro_rules! key {
    ($field:ident) => {{
        let _: fn(&$crate::params::Params) -> &Option<String> = |params| &params.$field;
        stringify!($field)
    }};
}
pub(crate) use key;

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub(crate) struct Params {
    pub host: Option<String>,
    pub schema: Option<String>,
    pub sslmode: Option<String>,
    pub sslaccept: Option<String>,
    pub sslcert: Option<String>,
    pub sslrootcert: Option<String>,
    pub sslidentity: Option<String>,
    pub connection_limit: Option<String>,
    pub pool_timeout: Option<String>,
    pub socket_timeout: Option<String>,
    pub max_idle_connection_lifetime: Option<String>,
    pub pgbouncer: Option<String>,
    pub statement_cache_size: Option<String>,
    pub application_name: Option<String>,
    pub options: Option<String>,
}

impl Params {
    pub(crate) fn from_url(source: &'static str, url: &Url) -> Result<Self, Error> {
        Self::from_query(source, url.query().unwrap_or_default())
    }

    pub(crate) fn from_query(source: &'static str, query: &str) -> Result<Self, Error> {
        let query: serde_json::Map<String, serde_json::Value> =
            form_urlencoded::parse(query.as_bytes())
                .filter(|(_, value)| !value.is_empty())
                .map(|(key, value)| {
                    (
                        key.into_owned(),
                        serde_json::Value::String(value.into_owned()),
                    )
                })
                .collect();
        serde_json::from_value(serde_json::Value::Object(query))
            .map_err(|_| Error::Url { setting: source })
    }

    pub(crate) fn ssl_mode(&self) -> SslModeText {
        self.sslmode.as_deref().map_or(SslModeText::Prefer, |text| {
            text.parse().unwrap_or(SslModeText::Unknown)
        })
    }

    /// Whether the url asks for a verified connection in libpq's spelling, which Prisma does not read.
    pub(crate) fn verifies_in_libpq(&self) -> bool {
        self.ssl_mode().verifies() || self.sslrootcert.is_some()
    }
}
