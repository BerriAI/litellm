//! The operator's URL, parsed once into the decoded fields a client that takes fields reads.

use litellm_secret_value::SecretValue;
use percent_encoding::percent_decode_str;
use std::path::PathBuf;
use url::{Host, Url};

use crate::{
    Error,
    source::{Key, Query, Setting, written::WrittenUrl},
    tls::{Requested, Server},
};

pub(crate) const DEFAULT_PORT: u16 = 5432;
/// The host of a url that names only a Unix socket in `?host=`. The `url` crate refuses credentials without one.
const SOCKET_HOST: &str = "localhost";

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString)]
#[strum(serialize_all = "lowercase")]
enum Scheme {
    Postgresql,
    Postgres,
}

/// Where a url connects and as whom, decoded. A consumer that needs a port or a database supplies its own
/// default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Target {
    pub host: String,
    pub port: Option<u16>,
    pub username: String,
    pub password: Option<SecretValue>,
    pub database: Option<String>,
}

/// A database url for a client that takes fields, such as the pool: its target, its ordered settings, and the TLS
/// they ask for.
#[derive(Debug)]
pub(crate) struct DatabaseUrl {
    pub(crate) setting: Setting,
    pub(crate) target: Target,
    pub(crate) query: Query,
    pub(crate) tls: Requested,
}

impl DatabaseUrl {
    pub(crate) fn parse(setting: Setting, text: &str) -> Result<Self, Error> {
        let text = text.trim_end_matches(|character: char| character <= ' ');
        let written = WrittenUrl::cut(text).ok_or(Error::Url { setting })?;
        let query = Query::parse(written.query());
        Ok(Self::from_fields(
            setting,
            Target::read(setting, written, &query)?,
            query,
        ))
    }

    pub(crate) fn from_fields(setting: Setting, target: Target, query: Query) -> Self {
        Self {
            setting,
            target,
            tls: Requested::read(&query),
            query,
        }
    }

    pub(crate) fn server(&self) -> Server {
        match self.query.get(Key::Host) {
            Some(path) => Server::Socket(PathBuf::from(path)),
            None => Server::Tcp {
                host: self.target.host.clone(),
                port: self.target.port.unwrap_or(DEFAULT_PORT),
            },
        }
    }
}

impl Target {
    fn read(setting: Setting, written: WrittenUrl, query: &Query) -> Result<Self, Error> {
        let names_no_server = written.server().is_empty();
        let written = match names_no_server {
            true => written.with_server(SOCKET_HOST),
            false => written,
        };
        let url = Url::parse(&written.to_string()).map_err(|_| Error::Url { setting })?;
        url.scheme().parse::<Scheme>().map_err(|_| Error::Scheme {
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
        if (names_no_server && query.get(Key::Host).is_none()) || username.is_empty() {
            return Err(Error::Incomplete { setting });
        }
        Ok(Self {
            host,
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
    #[case::a_leading_control_character("\u{1}postgresql://u@db/x?sslmode=require&schema=s")]
    #[case::tabs_and_line_breaks("postgresql://u@d\tb/x?ssl\r\nmode=require&schema=s")]
    #[case::scheme_in_upper_case("POSTGRESQL://u@db/x?sslmode=require&schema=s")]
    fn a_url_spelled_loosely_reads_as_its_clean_spelling(#[case] text: &str) {
        let loose = DatabaseUrl::parse(Setting::DatabaseUrl, text).unwrap();
        let clean = DatabaseUrl::parse(Setting::DatabaseUrl, CLEAN).unwrap();

        assert_eq!(loose.query, clean.query);
        assert_eq!(loose.target, clean.target);
    }
}
