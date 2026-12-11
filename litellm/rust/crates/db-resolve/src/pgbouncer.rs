//! The in-container PgBouncer's configuration. PgBouncer is a Postgres client of the database the operator's
//! `DATABASE_URL` names, and a server on loopback for the proxy, which connects to it with the pooled URL.
//! `options` is read the way the Rust pool reads it.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use litellm_db::SslMode;
use litellm_python_compat::{pystr, repr::str_repr};
use litellm_secret_value::SecretValue;

use crate::{
    DatabaseUrl, PgBouncerRefusal, render,
    source::{Authority, ChannelBinding, DEFAULT_PORT, Key, Options},
    tls::{CaFile, Server, Settled},
};

const LISTEN_ADDR: &str = "127.0.0.1";
const POOL_USER: &str = "litellm_pgbouncer";
const USERLIST_NAME: &str = "userlist.txt";
const CA_NAME: &str = "server-ca.pem";
const ENABLED: &str = "true";

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::Display)]
#[strum(serialize_all = "kebab-case")]
enum Mode {
    Disable,
    Allow,
    Prefer,
    Require,
    VerifyCa,
    VerifyFull,
}

/// PgBouncer can only verify a server against a CA file.
#[derive(Debug)]
pub struct ConnectOptions {
    mode: Mode,
    ca_file: Option<CaFile>,
}

impl ConnectOptions {
    fn new(mode: Mode, ca_file: Option<CaFile>) -> Result<Self, PgBouncerRefusal> {
        if matches!(mode, Mode::VerifyCa | Mode::VerifyFull) && ca_file.is_none() {
            return Err(PgBouncerRefusal::CaFile);
        }
        Ok(Self { mode, ca_file })
    }

    pub fn ca_source(&self) -> Option<&Path> {
        self.ca_file.as_ref().map(|file| file.0.as_path())
    }

    /// PgBouncer reads the runtime copy after dropping privileges.
    pub fn with_runtime_ca(mut self, copy: &Path) -> Self {
        self.ca_file = self.ca_file.map(|_| CaFile(copy.into()));
        self
    }
}

impl ConnectOptions {
    /// The TLS the url settled on, which the pool and psycopg connect with too. PgBouncer cannot verify against
    /// the system roots, and a mode no client knows is refused rather than read as `prefer`.
    fn upstream(url: &DatabaseUrl, tls: Settled) -> Result<Self, PgBouncerRefusal> {
        if let Some(text) = url.query.get(Key::Sslmode)
            && text.parse::<Mode>().is_err()
        {
            return Err(PgBouncerRefusal::Mode(str_repr(text)));
        }
        let (mode, root) = tls.ssl();
        let mode = match mode {
            SslMode::Disable => Mode::Disable,
            SslMode::Prefer => Mode::Prefer,
            SslMode::Require => Mode::Require,
            SslMode::VerifyCa => Mode::VerifyCa,
            SslMode::VerifyFull => Mode::VerifyFull,
        };
        Self::new(mode, root.map(CaFile))
    }
}

impl fmt::Display for ConnectOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "server_tls_sslmode = {}", self.mode)?;
        if let Some(ca) = self.ca_source() {
            write!(f, "\nserver_tls_ca_file = {}", ca.display())?;
        }
        Ok(())
    }
}

/// The `LITELLM_PGBOUNCER_*` settings and where the supervisor keeps PgBouncer's files.
pub struct Settings<'a> {
    pub port: u16,
    pub max_db_connections: u64,
    pub max_client_conn: u64,
    pub runtime_dir: &'a Path,
    pub run_as_user: Option<&'a str>,
}

/// Who the proxy logs in to PgBouncer as.
pub enum Login<'a> {
    /// The pool user, with the password made at startup.
    Pool { password: &'a str },
    /// The database user, whom the auth file also lists, for a container that did not start PgBouncer.
    Upstream,
}

/// The ini PgBouncer runs with and what the proxy needs to connect through it.
#[derive(Debug)]
pub struct Plan {
    ini: String,
    upstream: Authority,
    listen_port: u16,
    pooled_pairs: Vec<(String, String)>,
    ca_source: Option<PathBuf>,
}

impl Plan {
    /// The plan for `url`. The upstream password stays out of the ini, so PgBouncer reads it from the auth
    /// file, which the supervisor can rewrite while PgBouncer runs.
    pub fn new(
        url: &DatabaseUrl,
        tls: Settled,
        settings: &Settings<'_>,
    ) -> Result<Self, PgBouncerRefusal> {
        let authority = &url.authority;
        let Some(dbname) = authority.database.as_deref() else {
            return Err(PgBouncerRefusal::Incomplete);
        };
        if authority.username == POOL_USER {
            return Err(PgBouncerRefusal::PoolUser);
        }
        if url.query.last(Key::Sslidentity).is_some() || url.query.libpq_identity() {
            return Err(PgBouncerRefusal::ClientIdentity);
        }
        if url.query.channel_binding() == Some(ChannelBinding::Require) {
            return Err(PgBouncerRefusal::ChannelBinding);
        }
        let tls = ConnectOptions::upstream(url, tls)?;
        let ca_source = tls.ca_source().map(Path::to_path_buf);
        let tls = tls.with_runtime_ca(&settings.runtime_dir.join(CA_NAME));
        let connect_query = match url.query.last(Key::Options).unwrap_or_default() {
            "" => None,
            options => Some(connect_query(options)?),
        };
        let (host, port) = match url.server() {
            Server::Tcp { host, port } => (host, port),
            Server::Socket(directory) => (
                directory.to_string_lossy().into_owned(),
                authority.port.unwrap_or(DEFAULT_PORT),
            ),
        };
        let port = Some(port).filter(|port| *port != 0).unwrap_or(DEFAULT_PORT);
        let upstream = [
            format!("host={}", single_quoted(&host)),
            format!("port={port}"),
            format!("dbname={}", single_quoted(dbname)),
            format!("user={}", single_quoted(&authority.username)),
        ]
        .into_iter()
        .chain(connect_query.map(|query| format!("connect_query={}", single_quoted(&query))))
        .collect::<Vec<_>>()
        .join(" ");
        let ini = Ini {
            dbname,
            upstream: &upstream,
            tls: &tls,
            settings,
        }
        .to_string();
        let pooled_pairs = url
            .query
            .pairs()
            .filter(|(name, _)| name.parse::<Key>().ok().is_none_or(Key::kept_on_pooled_url))
            .map(|(name, value)| (name.to_owned(), value.to_owned()))
            .chain([(<&str>::from(Key::Pgbouncer).to_owned(), ENABLED.to_owned())])
            .collect();
        Ok(Self {
            ini,
            upstream: authority.clone(),
            listen_port: settings.port,
            pooled_pairs,
            ca_source,
        })
    }

    pub fn ini(&self) -> &str {
        &self.ini
    }

    /// The loopback URL the proxy connects to PgBouncer with, logged in as `login`.
    pub fn pooled_url(&self, login: &Login<'_>) -> String {
        let (username, password) = match login {
            Login::Pool { password } => (POOL_USER.to_owned(), Some(SecretValue::new(*password))),
            Login::Upstream => (
                self.upstream.username.clone(),
                self.upstream.password.clone(),
            ),
        };
        Pooled {
            authority: Authority {
                host: LISTEN_ADDR.to_owned(),
                port: Some(self.listen_port),
                username,
                password,
                ..self.upstream.clone()
            },
            pairs: &self.pooled_pairs,
        }
        .to_string()
    }

    pub fn upstream_user(&self) -> &str {
        &self.upstream.username
    }

    pub fn upstream_password(&self) -> Option<&str> {
        self.upstream.password.as_ref().map(SecretValue::expose)
    }

    /// The operator's CA bundle, which the supervisor copies into the runtime directory for PgBouncer.
    pub fn ca_source(&self) -> Option<&Path> {
        self.ca_source.as_deref()
    }
}

struct Pooled<'a> {
    authority: Authority,
    pairs: &'a [(String, String)],
}

impl fmt::Display for Pooled<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        render::write_url(
            f,
            &self.authority,
            self.pairs
                .iter()
                .map(|(name, value)| (name.as_str(), value.as_str())),
        )
    }
}

/// PgBouncer's auth file: the database user with the password PgBouncer logs in to Postgres with, and the
/// pool user the proxy logs in to PgBouncer as.
pub struct Userlist<'a> {
    pub upstream_user: &'a str,
    pub upstream_password: &'a str,
    pub pool_password: &'a str,
}

impl fmt::Display for Userlist<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        [
            (self.upstream_user, self.upstream_password),
            (POOL_USER, self.pool_password),
        ]
        .into_iter()
        .try_for_each(|(user, password)| {
            writeln!(f, "{} {}", double_quoted(user), double_quoted(password))
        })
    }
}

struct Ini<'a> {
    dbname: &'a str,
    upstream: &'a str,
    tls: &'a ConnectOptions,
    settings: &'a Settings<'a>,
}

impl fmt::Display for Ini<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let settings = self.settings;
        let runtime_dir = settings.runtime_dir;
        writeln!(f, "[databases]")?;
        writeln!(f, "{} = {}", self.dbname, self.upstream)?;
        writeln!(f)?;
        writeln!(f, "[pgbouncer]")?;
        writeln!(f, "listen_addr = {LISTEN_ADDR}")?;
        writeln!(f, "listen_port = {}", settings.port)?;
        writeln!(f, "unix_socket_dir = {}", runtime_dir.display())?;
        writeln!(
            f,
            "auth_file = {}",
            runtime_dir.join(USERLIST_NAME).display()
        )?;
        writeln!(f, "auth_type = scram-sha-256")?;
        writeln!(f, "stats_users = {POOL_USER}")?;
        writeln!(f, "pool_mode = transaction")?;
        writeln!(f, "max_client_conn = {}", settings.max_client_conn)?;
        writeln!(f, "default_pool_size = {}", settings.max_db_connections)?;
        writeln!(f, "max_db_connections = {}", settings.max_db_connections)?;
        writeln!(f, "ignore_startup_parameters = extra_float_digits")?;
        writeln!(f, "{}", self.tls)?;
        if let Some(user) = settings.run_as_user.filter(|user| !user.is_empty()) {
            writeln!(f, "user = {user}")?;
        }
        Ok(())
    }
}

/// PgBouncer refuses most `-c` settings in a client's `options`, so each new server connection runs them as
/// `SET` statements instead. Every client shares them, as every client shared the one `DATABASE_URL`.
fn connect_query(options: &str) -> Result<String, PgBouncerRefusal> {
    let Options { settings, unsent } = Options::read(options);
    if !unsent.is_empty() {
        return Err(PgBouncerRefusal::Options(str_repr(options)));
    }
    Ok(settings
        .iter()
        .map(|(name, value)| {
            format!(
                "SET {} TO {}",
                pystr::strip(name),
                single_quoted(pystr::strip(value))
            )
        })
        .collect::<Vec<_>>()
        .join("; "))
}

/// Quoted for SQL and for PgBouncer's `[databases]` connection string, which both double a literal `'`.
fn single_quoted(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// Quoted for PgBouncer's auth file, which doubles a literal `"`.
fn double_quoted(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\"\""))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use rstest::rstest;

    use super::{ConnectOptions, Login, Plan, PgBouncerRefusal, Settings, Userlist};
    use crate::{
        DatabaseUrl, Setting,
        tls::{Reply, Settled, Settling},
    };

    fn defaults() -> Settings<'static> {
        Settings {
            port: 6432,
            max_db_connections: 20,
            max_client_conn: 1000,
            runtime_dir: Path::new("/run/pgb"),
            run_as_user: None,
        }
    }

    fn parsed(url: &str) -> DatabaseUrl {
        DatabaseUrl::parse(Setting::DatabaseUrl, url).unwrap()
    }

    /// What `url` settles on when its server offers TLS.
    fn offered(url: &DatabaseUrl) -> Settled {
        match url.tls.clone().settling(url.server()) {
            Settling::Settled(settled) => settled,
            Settling::Ask { pending, .. } => pending.answer(Reply::Offers),
        }
    }

    fn planned(url: &str, settings: &Settings<'_>) -> Result<Plan, PgBouncerRefusal> {
        let url = parsed(url);
        Plan::new(&url, offered(&url), settings)
    }

    fn plan(query: &str) -> Plan {
        planned(&format!("postgresql://u@db:6543/x{query}"), &defaults()).unwrap()
    }

    fn tls_ini(query: &str) -> String {
        let url = parsed(&format!("postgresql://u@db/x{query}"));
        ConnectOptions::upstream(&url, offered(&url))
            .map_or_else(|error| error.to_string(), |options| options.to_string())
    }

    #[rstest]
    #[case::no_tls_keys("", "server_tls_sslmode = prefer")]
    #[case::allow_reads_as_prefer("?sslmode=allow", "server_tls_sslmode = prefer")]
    #[case::a_ca_without_verification_checks_nothing(
        "?sslmode=require&sslcert=/ca.pem",
        "server_tls_sslmode = require"
    )]
    #[case::strict_require_verifies(
        "?sslmode=require&sslcert=/ca.pem&sslaccept=strict",
        "server_tls_sslmode = verify-full\nserver_tls_ca_file = /ca.pem"
    )]
    #[case::verify_ca_checks_only_the_chain(
        "?sslmode=verify-ca&sslcert=/ca.pem",
        "server_tls_sslmode = verify-ca\nserver_tls_ca_file = /ca.pem"
    )]
    #[case::a_libpq_root_names_the_ca(
        "?sslmode=verify-full&sslrootcert=/ca.pem",
        "server_tls_sslmode = verify-full\nserver_tls_ca_file = /ca.pem"
    )]
    #[case::the_system_roots_are_refused(
        "?sslmode=verify-full",
        "DATABASE_URL asks for a verified TLS connection but names no CA bundle; add sslcert=<ca.pem> (or sslrootcert=) so the in-container PgBouncer can verify Postgres"
    )]
    #[case::the_last_mode_wins("?sslmode=require&sslmode=disable", "server_tls_sslmode = disable")]
    #[case::an_empty_mode_reads_as_prefer("?sslmode=", "server_tls_sslmode = prefer")]
    #[case::an_unknown_mode_is_refused(
        "?sslmode=VERIFY-FULL",
        "unsupported sslmode 'VERIFY-FULL' on DATABASE_URL"
    )]
    fn pgbouncer_checks_what_the_pool_checks(#[case] query: &str, #[case] expected: &str) {
        assert_eq!(tls_ini(query), expected);
    }

    #[test]
    fn the_ini_carries_the_upstream_tls_and_the_runtime_paths() {
        let settings = Settings {
            port: 7000,
            max_db_connections: 5,
            max_client_conn: 9,
            runtime_dir: Path::new("/"),
            run_as_user: Some("nobody"),
        };
        let plan = planned(
            "postgresql://u@DB:6543/x?sslmode=require&sslaccept=strict&sslcert=/ca.pem",
            &settings,
        )
        .unwrap();

        assert_eq!(
            plan.ini(),
            "[databases]\nx = host='db' port=6543 dbname='x' user='u'\n\n[pgbouncer]\nlisten_addr = 127.0.0.1\n\
             listen_port = 7000\nunix_socket_dir = /\nauth_file = /userlist.txt\nauth_type = scram-sha-256\n\
             stats_users = litellm_pgbouncer\npool_mode = transaction\nmax_client_conn = 9\ndefault_pool_size = 5\n\
             max_db_connections = 5\nignore_startup_parameters = extra_float_digits\n\
             server_tls_sslmode = verify-full\nserver_tls_ca_file = /server-ca.pem\nuser = nobody\n"
        );
        assert_eq!(plan.ca_source(), Some(Path::new("/ca.pem")));
    }

    #[rstest]
    #[case::ipv6(
        "postgresql://u@[0:0:0:0:0:0:0:1]/x",
        "host='::1' port=5432 dbname='x' user='u'"
    )]
    #[case::a_socket_directory_is_the_host(
        "postgresql://u@db/x?host=/run/pg",
        "host='/run/pg' port=5432 dbname='x' user='u'"
    )]
    #[case::a_tcp_host_parameter_on_the_urls_port(
        "postgresql://u@db.invalid:5433/x?host=localhost",
        "host='localhost' port=5433 dbname='x' user='u'"
    )]
    #[case::decoded_names(
        "postgresql://o%27neil@db/my%20db",
        "host='db' port=5432 dbname='my db' user='o''neil'"
    )]
    fn the_upstream_connects_where_the_url_points(#[case] url: &str, #[case] upstream: &str) {
        let plan = planned(url, &defaults()).unwrap();
        let line = plan.ini().lines().nth(1).unwrap().to_owned();

        assert_eq!(line.split_once(" = ").unwrap().1, upstream);
    }

    #[rstest]
    #[case::two_settings(
        "?options=-cstatement_timeout%3D5000%20--lock_timeout%3D10",
        " connect_query='SET statement_timeout TO ''5000''; SET lock_timeout TO ''10'''"
    )]
    #[case::quotes_stay_in_the_value(
        "?options=-c%20search_path%3D%22it%27s%22",
        " connect_query='SET search_path TO ''\"it''''s\"'''"
    )]
    #[case::an_unclosed_quote_is_an_ordinary_character(
        "?options=-c%20a%3D%27x",
        " connect_query='SET a TO ''''''x'''"
    )]
    #[case::a_backslash_keeps_a_space_in_the_value(
        "?options=-c%20search_path%3Da%5C%20b",
        " connect_query='SET search_path TO ''a b'''"
    )]
    #[case::a_dash_in_a_name_is_an_underscore(
        "?options=--lock-timeout%3D10",
        " connect_query='SET lock_timeout TO ''10'''"
    )]
    #[case::an_empty_last_value_wins("?options=-c%20a%3D1&options=", "")]
    fn options_become_the_connect_query(#[case] query: &str, #[case] connect_query: &str) {
        let line = plan(query).ini().lines().nth(1).unwrap().to_owned();

        assert_eq!(
            line,
            format!("x = host='db' port=6543 dbname='x' user='u'{connect_query}")
        );
    }

    #[rstest]
    #[case::repeated_keys_keep_their_order(
        "?schema=a&schema=b&connection_limit=&schema=",
        "/x?schema=a&schema=b&connection_limit=&schema=&pgbouncer=true"
    )]
    #[case::values_keep_what_they_decode_to(
        "?application_name=my%20app&x=a%2Bb&y=%C3%A9&w=a/b&v=a+b",
        "/x?application_name=my%20app&x=a%2Bb&y=%C3%A9&w=a%2Fb&v=a%20b&pgbouncer=true"
    )]
    #[case::the_hop_to_postgres_stays_with_pgbouncer(
        "?host=/run/pg&sslmode=require&sslcert=/ca.pem&sslrootcert=/ca.pem&gssencmode=disable&options=-c%20a%3D1&pgbouncer=true&pool_timeout=5",
        "/x?pool_timeout=5&pgbouncer=true"
    )]
    #[case::session_and_unknown_keys_stay(
        "?application_name=a&connect_timeout=3&made_up=/x.pem",
        "/x?application_name=a&connect_timeout=3&made_up=%2Fx.pem&pgbouncer=true"
    )]
    #[case::the_fragment_is_dropped("?a=1#frag", "/x?a=1&pgbouncer=true")]
    fn the_pooled_url_keeps_the_pool_settings(#[case] query: &str, #[case] tail: &str) {
        let password = "secret";
        let pooled = plan(query).pooled_url(&Login::Pool { password });
        let login = ["litellm_pgbouncer", password].join(":");

        assert_eq!(pooled, format!("postgresql://{login}@127.0.0.1:6432{tail}"));
    }

    #[test]
    fn the_upstream_login_is_decoded_and_reencoded() {
        let password = "p%2Fw+d";
        let written = ["us%40er+x", password].join(":");
        let plan = planned(&format!("postgresql://{written}@db/x"), &defaults()).unwrap();
        let requoted = ["us%40er%2Bx", "p%2Fw%2Bd"].join(":");

        assert_eq!(plan.upstream_user(), "us@er+x");
        assert_eq!(plan.upstream_password(), Some("p/w+d"));
        assert_eq!(
            plan.pooled_url(&Login::Upstream),
            format!("postgresql://{requoted}@127.0.0.1:6432/x?pgbouncer=true")
        );
    }

    #[test]
    fn the_userlist_doubles_quotes() {
        let userlist = Userlist {
            upstream_user: "a\"b",
            upstream_password: "p",
            pool_password: "q",
        };

        assert_eq!(
            userlist.to_string(),
            "\"a\"\"b\" \"p\"\n\"litellm_pgbouncer\" \"q\"\n"
        );
    }

    #[rstest]
    #[case::no_database("postgresql://u@db/", "must carry a host")]
    #[case::the_pool_user("postgresql://litellm_pgbouncer@db/x", "cannot be named")]
    #[case::a_client_identity("postgresql://u@db/x?sslidentity=", "client certificates")]
    #[case::a_libpq_client_certificate(
        "postgresql://u@db/x?sslcert=/client.pem&sslkey=/client.key",
        "client certificates"
    )]
    #[case::an_unknown_mode("postgresql://u@db/x?sslmode=bogus", "unsupported sslmode")]
    #[case::required_channel_binding(
        "postgresql://u@db/x?channel_binding=require",
        "channel_binding=require"
    )]
    #[case::verification_without_a_ca(
        "postgresql://u@db/x?sslmode=verify-full",
        "names no CA bundle"
    )]
    #[case::an_option_that_is_not_a_setting("postgresql://u@db/x?options=foo", "cannot translate")]
    #[case::a_flag_whose_value_is_not_a_setting(
        "postgresql://u@db/x?options=-c%20-c%20a%3D1",
        "cannot translate"
    )]
    fn a_url_pgbouncer_cannot_serve_is_refused(#[case] url: &str, #[case] reason: &str) {
        let refusal = planned(url, &defaults())
            .err()
            .map(|error| error.to_string());

        assert!(
            refusal.as_deref().is_some_and(|text| text.contains(reason)),
            "{refusal:?}"
        );
    }

    #[rstest]
    #[case::verify_full("verify-full")]
    #[case::verify_ca("verify-ca")]
    fn a_libpq_spelled_url_checks_what_the_native_pool_checks(#[case] mode: &str) {
        let plan = plan(&format!("?sslmode={mode}&sslrootcert=/certs/ca.pem"));

        assert!(plan.ini.contains(&format!(
            "server_tls_sslmode = {mode}\nserver_tls_ca_file = /run/pgb/server-ca.pem\n"
        )));
        assert_eq!(plan.ca_source(), Some(Path::new("/certs/ca.pem")));
        assert!(
            plan.pooled_url(&Login::Upstream)
                .ends_with("@127.0.0.1:6432/x?pgbouncer=true")
        );
    }
}
