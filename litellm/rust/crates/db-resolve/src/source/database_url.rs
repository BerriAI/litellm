//! The operator's URL, parsed once into the decoded fields every consumer reads.

use litellm_secret_value::SecretValue;
use percent_encoding::percent_decode_str;
use std::{fmt, path::PathBuf};
use url::{Host, Url};

use crate::{
    Error, render,
    source::{Key, Query, Setting},
    tls::{Requested, Server},
};

pub(crate) const DEFAULT_PORT: u16 = 5432;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
#[strum(serialize_all = "lowercase")]
pub(crate) enum Scheme {
    Postgresql,
    Postgres,
}

/// Where a url connects and as whom, decoded. A consumer that needs a port or a database supplies its own
/// default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Authority {
    pub scheme: Scheme,
    pub host: String,
    pub port: Option<u16>,
    pub username: String,
    pub password: Option<SecretValue>,
    pub database: Option<String>,
}

/// A database url every consumer can read: its authority, its ordered settings, and the TLS they ask for.
#[derive(Debug)]
pub struct DatabaseUrl {
    pub(crate) setting: Setting,
    pub(crate) authority: Authority,
    pub(crate) query: Query,
    pub(crate) tls: Requested,
}

/// A url rendered from its fields in the spelling it was written in.
pub struct AsWritten<'a>(&'a DatabaseUrl);

impl fmt::Display for AsWritten<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        render::write_url(formatter, &self.0.authority, self.0.query.pairs())
    }
}

impl DatabaseUrl {
    /// Refuses a libpq client certificate, which neither the pool nor quaint can load.
    pub(crate) fn check_identity(&self) -> Result<(), Error> {
        match self.query.libpq_identity() {
            true => Err(Error::LibpqIdentity {
                setting: self.setting,
            }),
            false => Ok(()),
        }
    }

    pub fn as_written(&self) -> AsWritten<'_> {
        AsWritten(self)
    }

    pub fn parse(setting: Setting, text: &str) -> Result<Self, Error> {
        let url = Url::parse(text).map_err(|error| match error {
            url::ParseError::EmptyHost => Error::Incomplete { setting },
            _ => Error::Url { setting },
        })?;
        let query = Query::from_url(&url);
        Ok(Self::from_fields(
            setting,
            Authority::read(setting, &url, &query)?,
            query,
        ))
    }

    pub(crate) fn from_fields(setting: Setting, authority: Authority, query: Query) -> Self {
        Self {
            setting,
            authority,
            tls: Requested::read(&query),
            query,
        }
    }

    pub(crate) fn server(&self) -> Server {
        match self.query.get(Key::Host) {
            Some(path) => Server::Socket(PathBuf::from(path)),
            None => Server::Tcp {
                host: self.authority.host.clone(),
                port: self.authority.port.unwrap_or(DEFAULT_PORT),
            },
        }
    }
}

impl Authority {
    fn read(setting: Setting, url: &Url, query: &Query) -> Result<Self, Error> {
        let scheme = url.scheme().parse().map_err(|_| Error::Scheme {
            setting,
            scheme: url.scheme().to_owned(),
        })?;
        let host = match url.host() {
            Some(Host::Domain(name)) => name.to_lowercase(),
            Some(Host::Ipv4(address)) => address.to_string(),
            Some(Host::Ipv6(address)) => address.to_string(),
            None => String::new(),
        };
        let username = percent_decode(url.username());
        if (host.is_empty() && query.get(Key::Host).is_none()) || username.is_empty() {
            return Err(Error::Incomplete { setting });
        }
        Ok(Self {
            scheme,
            host: if host.is_empty() {
                "localhost".to_owned()
            } else {
                host
            },
            port: url.port(),
            username,
            password: url
                .password()
                .map(percent_decode)
                .filter(|password| !password.is_empty())
                .map(SecretValue::new),
            database: Some(percent_decode(url.path().trim_start_matches('/')))
                .filter(|database| !database.is_empty()),
        })
    }
}

fn percent_decode(text: &str) -> String {
    percent_decode_str(text).decode_utf8_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::DatabaseUrl;
    use crate::Setting;

    const CLEAN: &str = "postgresql://u@db/x?sslmode=require&schema=s";

    #[rstest]
    #[case::leading_and_trailing_space(" postgresql://u@db/x?sslmode=require&schema=s \n")]
    #[case::tabs_and_line_breaks("postgresql://u@d\tb/x?ssl\nmode=require&schema=s\r")]
    #[case::scheme_in_upper_case("POSTGRESQL://u@db/x?sslmode=require&schema=s")]
    fn a_url_spelled_loosely_reads_as_its_clean_spelling(#[case] text: &str) {
        let loose = DatabaseUrl::parse(Setting::DatabaseUrl, text).unwrap();
        let clean = DatabaseUrl::parse(Setting::DatabaseUrl, CLEAN).unwrap();

        assert_eq!(loose.query, clean.query);
        assert_eq!(loose.authority, clean.authority);
    }
}
