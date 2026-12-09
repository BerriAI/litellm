use std::iter;

use litellm_db::{ClientIdentity, ConnectOptions, PoolLimits, SslMode};
use litellm_python_compat::number;

use crate::{
    Error, Expected, Ignored,
    database_url::DatabaseUrl,
    query::{ChannelBinding, Key, Query},
    tls::{Server, Tls},
};

const PRISMA_APPLICATION_NAME: &str = "litellm-prisma";
const NATIVE_APPLICATION_NAME: &str = "litellm-native";
const DEFAULT_STATEMENT_CACHE_SIZE: usize = 100;
/// What Prisma's query engine waits for a new connection when nothing sets `connect_timeout`: "Connection
/// timeout: `0` (no timeout) vs v6's `5s`", https://www.prisma.io/docs/orm/overview/databases/postgresql
/// (read 2026-12-05).
pub const PRISMA_CONNECT_TIMEOUT_SECONDS: f64 = 5.0;
const ENABLED: &str = "true";

/// How a host's value meets what the url pins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule<T> {
    /// The host's value replaces the url's.
    OverUrl(T),
    /// The url's value wins, and the host's is the default.
    UnderUrl(T),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    pub max_connections: Rule<u32>,
    pub acquire_timeout: Rule<Option<f64>>,
    pub connect_timeout: Rule<Option<f64>>,
    pub idle_timeout: Rule<Option<f64>>,
    pub socket_timeout: Rule<Option<f64>>,
}

/// What a host sets on top of the url it connects with.
#[derive(Clone, Debug, PartialEq)]
pub struct Overlay {
    pub limits: Limits,
    pub unnamed_statements: bool,
    pub session_timeouts: Vec<(&'static str, i64)>,
    pub client_identity: Option<ClientIdentity>,
}

/// Prisma's own default, which the pool takes when the url pins no `pool_timeout`.
const PRISMA_POOL_TIMEOUT_SECONDS: f64 = 10.0;

impl Overlay {
    pub fn python(max_connections: u32, client_identity: Option<ClientIdentity>) -> Self {
        Self {
            limits: Limits {
                max_connections: Rule::OverUrl(max_connections),
                acquire_timeout: Rule::UnderUrl(Some(PRISMA_POOL_TIMEOUT_SECONDS)),
                connect_timeout: Rule::UnderUrl(Some(PRISMA_CONNECT_TIMEOUT_SECONDS)),
                idle_timeout: Rule::UnderUrl(None),
                socket_timeout: Rule::UnderUrl(None),
            },
            unnamed_statements: false,
            session_timeouts: Vec::new(),
            client_identity,
        }
    }
}

pub(crate) fn endpoint(
    location: &DatabaseUrl,
    overlay: &Overlay,
    tls: Tls,
) -> Result<(ConnectOptions, Vec<Ignored>), Error> {
    let authority = location.authority()?;
    let query = &location.query;
    let channel_binding = query
        .pairs()
        .filter(|(name, _)| name.parse() == Ok(Key::ChannelBinding))
        .filter_map(|(_, value)| value.parse::<ChannelBinding>().ok())
        .last();
    if channel_binding == Some(ChannelBinding::Require) {
        return Err(Error::ChannelBinding {
            setting: location.source,
        });
    }
    let limits = &overlay.limits;
    let (ssl_mode, ssl_root_cert) = tls.ssl();
    let (options, unsent) = session_options(query, &overlay.session_timeouts);
    let max_connections = match (limits.max_connections, query.get(Key::ConnectionLimit)) {
        (Rule::UnderUrl(_), Some(text)) => text
            .parse::<u32>()
            .ok()
            .filter(|limit| *limit > 0)
            .ok_or_else(|| invalid(location, Key::ConnectionLimit, Expected::PositiveInteger))?,
        (Rule::OverUrl(limit) | Rule::UnderUrl(limit), _) => limit,
    };
    let unnamed = overlay.unnamed_statements || query.get(Key::Pgbouncer) == Some(ENABLED);
    let statement_cache_capacity = match (unnamed, query.get(Key::StatementCacheSize)) {
        (true, _) => 0,
        (false, Some(text)) => text.parse::<usize>().map_err(|_| {
            invalid(
                location,
                Key::StatementCacheSize,
                Expected::NonNegativeInteger,
            )
        })?,
        (false, None) => DEFAULT_STATEMENT_CACHE_SIZE,
    };
    let uses_tls = ssl_mode != SslMode::Disable;
    let ssl_client = overlay.client_identity.clone().filter(|_| uses_tls);
    let pins_identity = query.get(Key::Sslidentity).is_some();
    let unsent_identity = (pins_identity && uses_tls && ssl_client.is_none()).then(|| Ignored {
        setting: format!("{} ?{}", location.source, Key::Sslidentity),
        consequence: "the native pool sends no client certificate, so a server that requires one refuses its connections",
    });
    let ignored = unsent
        .into_iter()
        .map(|token| Ignored {
            setting: format!("{} {} {token}", location.source, Key::Options),
            consequence: "only -c name=value settings can be sent at startup",
        })
        .chain(unsent_identity)
        .collect();
    let endpoint = ConnectOptions {
        host: match &location.server {
            Server::Tcp { host, .. } => host.clone(),
            Server::Socket(_) => authority.host.clone(),
        },
        port: authority.port,
        socket: match &location.server {
            Server::Socket(path) => Some(path.clone()),
            Server::Tcp { .. } => None,
        },
        username: authority.username.clone(),
        password: authority.password.clone(),
        database: authority.database.clone(),
        ssl_mode,
        ssl_root_cert,
        ssl_client,
        application_name: Some(match query.get(Key::ApplicationName) {
            Some(name) if name != PRISMA_APPLICATION_NAME => name.to_owned(),
            _ => NATIVE_APPLICATION_NAME.to_owned(),
        }),
        schema: query.get(Key::Schema).map(str::to_owned),
        options,
        statement_cache_capacity,
        pool: PoolLimits {
            max_connections,
            acquire_timeout_seconds: seconds(location, Key::PoolTimeout, limits.acquire_timeout)?,
            connect_timeout_seconds: seconds(
                location,
                Key::ConnectTimeout,
                limits.connect_timeout,
            )?,
            idle_timeout_seconds: seconds(
                location,
                Key::MaxIdleConnectionLifetime,
                limits.idle_timeout,
            )?,
            socket_timeout_seconds: seconds(location, Key::SocketTimeout, limits.socket_timeout)?,
        },
    };
    Ok((endpoint, ignored))
}

fn invalid(location: &DatabaseUrl, key: Key, expected: Expected) -> Error {
    Error::Invalid {
        setting: format!("{} ?{key}", location.source),
        expected,
    }
}

fn seconds(
    location: &DatabaseUrl,
    key: Key,
    rule: Rule<Option<f64>>,
) -> Result<Option<f64>, Error> {
    let read = || {
        location
            .query
            .get(key)
            .map(|text| {
                number::float(text).ok_or_else(|| invalid(location, key, Expected::Seconds))
            })
            .transpose()
    };
    let value = match rule {
        Rule::OverUrl(Some(value)) => Some(value),
        Rule::OverUrl(None) => read()?,
        Rule::UnderUrl(default) => read()?.or(default),
    };
    Ok(value.filter(|seconds| *seconds != 0.0))
}

fn session_options(
    query: &Query,
    timeouts: &[(&'static str, i64)],
) -> (Vec<(String, String)>, Vec<String>) {
    let pinned = query.get(Key::Options).unwrap_or_default();
    let (settings, unsent): (Vec<(String, String)>, Vec<String>) = match shlex::split(pinned) {
        Some(tokens) => {
            let folded = fold(&tokens);
            (
                folded.iter().filter_map(|token| setting(token)).collect(),
                folded
                    .iter()
                    .filter(|token| setting(token).is_none())
                    .cloned()
                    .collect(),
            )
        }
        None => (Vec::new(), vec![pinned.to_owned()]),
    };
    let configured: Vec<(String, String)> = timeouts
        .iter()
        .filter(|timeout| !settings.iter().any(|(name, _)| name.as_str() == timeout.0))
        .map(|(name, milliseconds)| ((*name).to_owned(), milliseconds.to_string()))
        .collect();
    (settings.into_iter().chain(configured).collect(), unsent)
}

fn fold(tokens: &[String]) -> Vec<String> {
    let previous = iter::once(None).chain(tokens.iter().map(Some));
    let following = tokens.iter().skip(1).map(Some).chain(iter::once(None));
    tokens
        .iter()
        .zip(previous)
        .zip(following)
        .filter(|((_, previous), _)| previous.is_none_or(|token| token.as_str() != "-c"))
        .map(|((token, _), following)| match following {
            Some(next) if token.as_str() == "-c" => format!("-c{next}"),
            _ => token.clone(),
        })
        .collect()
}

fn setting(token: &str) -> Option<(String, String)> {
    let rest = token
        .strip_prefix("-c")
        .or_else(|| token.strip_prefix("--"))?;
    let (name, value) = rest.split_once('=')?;
    Some((name.to_owned(), value.to_owned()))
}
