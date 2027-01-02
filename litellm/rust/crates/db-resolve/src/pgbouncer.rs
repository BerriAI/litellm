//! The in-container PgBouncer's configuration. PgBouncer is a Postgres client of the database the operator's
//! `DATABASE_URL` names, and a server on loopback for the proxy, which connects to it with the pooled URL.
//! `options` is read the way the Rust pool reads it.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use litellm_python_compat::{pystr, repr::str_repr};
use litellm_secret_value::SecretValue;

use crate::{
    PgBouncerRefusal,
    source::{Key, Query, WrittenUrl, encode},
    tls::{CaFile, SslAccept},
};

const LISTEN_ADDR: &str = "127.0.0.1";
const POOL_USER: &str = "litellm_pgbouncer";
const USERLIST_NAME: &str = "userlist.txt";
const CA_NAME: &str = "server-ca.pem";
const ENABLED: &str = "true";

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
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
pub struct ServerTls {
    mode: Mode,
    ca_file: Option<CaFile>,
}

impl ServerTls {
    fn new(mode: Mode, ca_file: Option<CaFile>) -> Result<Self, PgBouncerRefusal> {
        if matches!(mode, Mode::VerifyCa | Mode::VerifyFull) && ca_file.is_none() {
            return Err(PgBouncerRefusal::CaFile);
        }
        Ok(Self { mode, ca_file })
    }

    pub fn sslmode(&self) -> &'static str {
        self.mode.into()
    }

    pub fn ca_source(&self) -> Option<&Path> {
        self.ca_file.as_ref().map(|file| file.0.as_path())
    }
}

/// PgBouncer's own reading of a url's TLS, which is not the shared one: it reads the last `sslmode`, `sslcert`
/// and `sslaccept` as written, takes only `sslcert` as the CA, writes the CA line even without verification,
/// passes `allow` through, and refuses a mode it does not know.
impl TryFrom<&Query> for ServerTls {
    type Error = PgBouncerRefusal;

    fn try_from(query: &Query) -> Result<Self, PgBouncerRefusal> {
        let text = query.last(Key::Sslmode).unwrap_or("prefer");
        let mode = text
            .parse()
            .map_err(|_| PgBouncerRefusal::Mode(str_repr(text)))?;
        let strict = query
            .last(Key::Sslaccept)
            .is_some_and(|accept| accept.parse() == Ok(SslAccept::Strict));
        let mode = match mode {
            Mode::VerifyCa | Mode::VerifyFull => Mode::VerifyFull,
            Mode::Require if strict => Mode::VerifyFull,
            other => other,
        };
        let ca_file = query
            .last(Key::Sslcert)
            .filter(|cert| !cert.is_empty())
            .map(|cert| CaFile(cert.into()));
        Self::new(mode, ca_file)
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
    pooled: WrittenUrl,
    upstream_user: String,
    upstream_password: Option<SecretValue>,
    listen_port: u16,
    ca_source: Option<PathBuf>,
}

impl Plan {
    /// The plan for the url `DATABASE_URL` holds. PgBouncer's `[databases]` line takes decoded fields, and the
    /// pooled url keeps the database as written, since Prisma reads both urls the same way. The upstream
    /// password stays out of the ini, so PgBouncer reads it from the auth file, which the supervisor can
    /// rewrite while PgBouncer runs.
    pub fn new(url: &str, settings: &Settings<'_>) -> Result<Self, PgBouncerRefusal> {
        let url = WrittenUrl::cut(url).ok_or(PgBouncerRefusal::Incomplete)?;
        let query = Query::parse(url.query());
        let (host, port) = url.host_and_port().ok_or(PgBouncerRefusal::Server)?;
        let (upstream_user, dbname) = (url.username(), url.database());
        if host.is_empty() || upstream_user.is_empty() || dbname.is_empty() {
            return Err(PgBouncerRefusal::Incomplete);
        }
        if upstream_user == POOL_USER {
            return Err(PgBouncerRefusal::PoolUser);
        }
        if query.last(Key::Sslidentity).is_some() {
            return Err(PgBouncerRefusal::ClientIdentity);
        }
        let tls = ServerTls::try_from(&query)?;
        let connect_query = connect_query(query.last(Key::Options).unwrap_or_default())?;
        let upstream = [
            format!("host={}", single_quoted(&host)),
            format!("port={port}"),
            format!("dbname={}", single_quoted(&dbname)),
            format!("user={}", single_quoted(&upstream_user)),
        ]
        .into_iter()
        .chain(connect_query.map(|query| format!("connect_query={}", single_quoted(&query))))
        .collect::<Vec<_>>()
        .join(" ");
        let ini = Ini {
            dbname: &dbname,
            upstream: &upstream,
            tls: &tls,
            settings,
        }
        .to_string();
        let pooled_query: Query = query
            .last_of_each()
            .filter(|(name, _)| name.parse::<Key>().ok().is_none_or(Key::kept_on_pooled_url))
            .map(|(name, value)| (name.to_owned(), value.to_owned()))
            .chain([(Key::Pgbouncer.to_string(), ENABLED.to_owned())])
            .collect();
        Ok(Self {
            ini,
            upstream_user,
            upstream_password: url.password(),
            pooled: url.with_query(&pooled_query),
            listen_port: settings.port,
            ca_source: tls.ca_source().map(Path::to_path_buf),
        })
    }

    pub fn ini(&self) -> &str {
        &self.ini
    }

    /// The loopback URL the proxy connects to PgBouncer with, logged in as `login`.
    pub fn pooled_url(&self, login: &Login<'_>) -> SecretValue {
        let userinfo = match login {
            Login::Pool { password } => format!("{POOL_USER}:{}", encode(password)),
            Login::Upstream => format!(
                "{}:{}",
                encode(&self.upstream_user),
                self.pooled.written_password().unwrap_or_default()
            ),
        };
        let server = format!("{LISTEN_ADDR}:{}", self.listen_port);
        let pooled = self.pooled.clone().with_authority(Some(userinfo), server);
        SecretValue::new(pooled.to_string())
    }

    pub fn upstream_user(&self) -> &str {
        &self.upstream_user
    }

    pub fn upstream_password(&self) -> Option<&str> {
        self.upstream_password.as_ref().map(SecretValue::expose)
    }

    /// The operator's CA bundle, which the supervisor copies into the runtime directory, because the user
    /// PgBouncer drops to often cannot read the original.
    pub fn ca_source(&self) -> Option<&Path> {
        self.ca_source.as_deref()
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
    tls: &'a ServerTls,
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
        writeln!(f, "server_tls_sslmode = {}", self.tls.sslmode())?;
        if self.tls.ca_source().is_some() {
            let runtime_copy = runtime_dir.join(CA_NAME);
            writeln!(f, "server_tls_ca_file = {}", runtime_copy.display())?;
        }
        if let Some(user) = settings.run_as_user.filter(|user| !user.is_empty()) {
            writeln!(f, "user = {user}")?;
        }
        Ok(())
    }
}

/// PgBouncer refuses most `-c` settings in a client's `options`, so each new server connection runs them as
/// `SET` statements instead, `None` when there are none. Every client shares them, as every client shared the
/// one `DATABASE_URL`.
fn connect_query(options: &str) -> Result<Option<String>, PgBouncerRefusal> {
    let settings = shlex::split(options)
        .and_then(|tokens| {
            crate::endpoint::fold(&tokens)
                .iter()
                .map(|token| crate::endpoint::setting(token))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| PgBouncerRefusal::Options(str_repr(options)))?;
    let statements: Vec<String> = settings
        .iter()
        .map(|(name, value)| {
            format!(
                "SET {} TO {}",
                pystr::strip(name),
                single_quoted(pystr::strip(value))
            )
        })
        .collect();
    Ok((!statements.is_empty()).then(|| statements.join("; ")))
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

    use super::{Login, Plan, ServerTls, Settings, Userlist};
    use crate::{PgBouncerRefusal, source::Query};

    fn defaults() -> Settings<'static> {
        Settings {
            port: 6432,
            max_db_connections: 20,
            max_client_conn: 1000,
            runtime_dir: Path::new("/run/pgb"),
            run_as_user: None,
        }
    }

    fn plan(query: &str) -> Plan {
        Plan::new(&format!("postgresql://u@db:6543/x{query}"), &defaults()).unwrap()
    }

    type Expected = Result<(&'static str, Option<&'static str>), &'static str>;

    const NO_CA: &str = "DATABASE_URL asks for a verified TLS connection but names no CA bundle; add sslcert=<ca.pem> (or sslrootcert=) so the in-container PgBouncer can verify Postgres";

    fn assert_reads(read: Result<ServerTls, PgBouncerRefusal>, expected: Expected) {
        let read = read.map_err(|error| error.to_string());
        let read = read
            .as_ref()
            .map(|tls| {
                (
                    tls.sslmode(),
                    tls.ca_source().and_then(|path| path.to_str()),
                )
            })
            .map_err(String::as_str);

        assert_eq!(read, expected);
    }

    #[rstest]
    #[case::no_tls_keys("", Ok(("prefer", None)))]
    #[case::allow_is_passed_through("sslmode=allow", Ok(("allow", None)))]
    #[case::a_ca_without_verification_is_still_written("sslmode=require&sslcert=/ca.pem", Ok(("require", Some("/ca.pem"))))]
    #[case::strict_require_verifies("sslmode=require&sslcert=/ca.pem&sslaccept=strict", Ok(("verify-full", Some("/ca.pem"))))]
    #[case::strict_verifies_only_under_require("sslmode=prefer&sslcert=/ca.pem&sslaccept=strict", Ok(("prefer", Some("/ca.pem"))))]
    #[case::verify_ca_verifies_the_host_too("sslmode=verify-ca&sslcert=/ca.pem", Ok(("verify-full", Some("/ca.pem"))))]
    #[case::only_sslcert_names_the_ca("sslmode=verify-full&sslrootcert=/ca.pem", Err(NO_CA))]
    #[case::the_last_mode_wins("sslmode=require&sslmode=disable", Ok(("disable", None)))]
    #[case::an_empty_mode_is_refused("sslmode=", Err("unsupported sslmode '' on DATABASE_URL"))]
    #[case::an_unknown_mode_is_refused(
        "sslmode=VERIFY-FULL",
        Err("unsupported sslmode 'VERIFY-FULL' on DATABASE_URL")
    )]
    #[case::an_unknown_accept_mode_does_not_verify("sslmode=require&sslaccept=yes&sslcert=/ca.pem", Ok(("require", Some("/ca.pem"))))]
    #[case::accepting_any_certificate_is_not_strict("sslmode=require&sslaccept=accept_invalid_certs&sslcert=/ca.pem", Ok(("require", Some("/ca.pem"))))]
    #[case::strict_alone_still_prefers("sslaccept=strict&sslcert=/ca.pem", Ok(("prefer", Some("/ca.pem"))))]
    #[case::verify_ca_needs_a_ca("sslmode=verify-ca", Err(NO_CA))]
    #[case::the_last_ca_wins("sslcert=/a.pem&sslcert=/b.pem", Ok(("prefer", Some("/b.pem"))))]
    #[case::a_last_empty_ca_names_none("sslcert=/a.pem&sslcert=", Ok(("prefer", None)))]
    fn pgbouncer_reads_a_urls_tls_its_own_way(#[case] query: &str, #[case] expected: Expected) {
        assert_reads(ServerTls::try_from(&Query::parse(query)), expected);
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
        let plan = Plan::new(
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
        "postgresql://u@[::1]:5433/x",
        "host='::1' port=5433 dbname='x' user='u'"
    )]
    #[case::an_ipv6_zone(
        "postgresql://u@[fe80::1%25eth0]/x",
        "host='fe80::1%25eth0' port=5432 dbname='x' user='u'"
    )]
    #[case::several_hosts("postgresql://u@a, B/x", "host='a, b' port=5432 dbname='x' user='u'")]
    #[case::port_zero("postgresql://u@db:0/x", "host='db' port=5432 dbname='x' user='u'")]
    #[case::a_socket_host_is_not_read(
        "postgresql://u@db/x?host=/run/pg",
        "host='db' port=5432 dbname='x' user='u'"
    )]
    #[case::decoded_names(
        "postgresql://o%27neil@db/my%20db",
        "host='db' port=5432 dbname='my db' user='o''neil'"
    )]
    fn the_upstream_connects_where_the_url_points(#[case] url: &str, #[case] upstream: &str) {
        let plan = Plan::new(url, &defaults()).unwrap();
        let line = plan.ini().lines().nth(1).unwrap().to_owned();

        assert_eq!(line.split_once(" = ").unwrap().1, upstream);
    }

    #[rstest]
    #[case::two_settings(
        "?options=-cstatement_timeout%3D5000%20--lock_timeout%3D10",
        " connect_query='SET statement_timeout TO ''5000''; SET lock_timeout TO ''10'''"
    )]
    #[case::a_quote_in_a_value(
        "?options=-c%20search_path%3D%22it%27s%22",
        " connect_query='SET search_path TO ''it''''s'''"
    )]
    #[case::a_padded_name_and_value(
        "?options=-c%20%22a%20%3D%20%201%20%22",
        " connect_query='SET a TO ''1'''"
    )]
    #[case::only_a_space("?options=%20", "")]
    #[case::an_empty_last_value_wins("?options=-c%20a%3D1&options=", "")]
    fn options_become_the_connect_query(#[case] query: &str, #[case] connect_query: &str) {
        let line = plan(query).ini().lines().nth(1).unwrap().to_owned();

        assert_eq!(
            line,
            format!("x = host='db' port=6543 dbname='x' user='u'{connect_query}")
        );
    }

    #[rstest]
    #[case::the_last_value_of_a_repeated_key(
        "?schema=a&schema=b&connection_limit=&schema=",
        "/x?connection_limit=&schema=&pgbouncer=true"
    )]
    #[case::values_keep_what_they_decode_to(
        "?application_name=my%20app&x=a%2Bb&y=%C3%A9&w=a/b&v=a+b",
        "/x?application_name=my%20app&x=a%2Bb&y=%C3%A9&w=a%2Fb&v=a%20b&pgbouncer=true"
    )]
    #[case::the_hop_to_postgres_stays_with_pgbouncer(
        "?host=/run/pg&sslmode=require&sslcert=/ca.pem&sslrootcert=/ca.pem&sslkey=/k&sslpassword=p&options=-c%20a%3D1&pgbouncer=true&pool_timeout=5",
        "/x?host=%2Frun%2Fpg&sslrootcert=%2Fca.pem&sslkey=%2Fk&pool_timeout=5&pgbouncer=true"
    )]
    #[case::session_and_unknown_keys_stay(
        "?application_name=a&connect_timeout=3&sslcrl=/crl.pem",
        "/x?application_name=a&connect_timeout=3&sslcrl=%2Fcrl.pem&pgbouncer=true"
    )]
    #[case::every_key_it_knows(
        "?host=h&schema=s&sslmode=require&sslaccept=strict&libpq_sslmode=verify-ca&sslcert=c&sslrootcert=r&sslpassword=p&sslkey=k&pgbouncer=false&connection_limit=1&pool_timeout=2&socket_timeout=3&connect_timeout=4&max_idle_connection_lifetime=60&statement_cache_size=0&application_name=a&options=-c%20a%3D1&client_encoding=e&service=v&gssencmode=g&krbsrvname=n&target_session_attrs=any&channel_binding=require",
        "/x?host=h&schema=s&sslrootcert=r&sslkey=k&connection_limit=1&pool_timeout=2&socket_timeout=3&connect_timeout=4&max_idle_connection_lifetime=60&statement_cache_size=0&application_name=a&client_encoding=e&service=v&krbsrvname=n&target_session_attrs=any&pgbouncer=true"
    )]
    #[case::the_fragment("?a=1#frag", "/x?a=1&pgbouncer=true#frag")]
    fn the_pooled_url_keeps_the_pool_settings(#[case] query: &str, #[case] tail: &str) {
        let password = "secret";
        let pooled = plan(query).pooled_url(&Login::Pool { password });
        let login = ["litellm_pgbouncer", password].join(":");

        assert_eq!(
            pooled.expose(),
            format!("postgresql://{login}@127.0.0.1:6432{tail}")
        );
    }

    #[rstest]
    #[case::a_name_prisma_does_not_decode("/my%24db")]
    #[case::raw_punctuation("/a$b+c")]
    fn the_pooled_url_keeps_the_database_as_written(#[case] path: &str) {
        let plan = Plan::new(&format!("postgresql://u@db{path}"), &defaults()).unwrap();

        assert!(
            plan.pooled_url(&Login::Upstream)
                .expose()
                .ends_with(&format!("@127.0.0.1:6432{path}?pgbouncer=true"))
        );
    }

    #[rstest]
    #[case::none("postgresql://u@db/x", None)]
    #[case::empty("postgresql://u:@db/x", Some(""))]
    fn an_empty_upstream_password_is_not_a_missing_one(
        #[case] url: &str,
        #[case] password: Option<&str>,
    ) {
        let plan = Plan::new(url, &defaults()).unwrap();

        assert_eq!(plan.upstream_password(), password);
    }

    #[test]
    fn the_upstream_user_is_reencoded_and_its_password_kept_as_written() {
        let password = "p%2Fw+d";
        let written = ["us%40er+x", password].join(":");
        let plan = Plan::new(&format!("postgresql://{written}@db/x"), &defaults()).unwrap();
        let requoted = ["us%40er%2Bx", password].join(":");

        assert_eq!(plan.upstream_user(), "us@er+x");
        assert_eq!(plan.upstream_password(), Some("p/w+d"));
        assert_eq!(
            plan.pooled_url(&Login::Upstream).expose(),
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
    #[case::no_host("postgresql://u@/x", "must carry a host")]
    #[case::keywords("host=db user=u dbname=x", "must carry a host")]
    #[case::a_port_that_is_not_a_number("postgresql://u@db:x/x", "one host")]
    #[case::a_signed_port("postgresql://u@db:+5433/x", "one host")]
    #[case::a_port_out_of_range("postgresql://u@db:70000/x", "one host")]
    #[case::a_name_in_brackets("postgresql://u@[foo]/x", "one host")]
    #[case::text_after_the_brackets("postgresql://u@[::1]junk/x", "one host")]
    #[case::a_stray_bracket("postgresql://u@db]/x", "one host")]
    #[case::the_pool_user("postgresql://litellm_pgbouncer@db/x", "cannot be named")]
    #[case::a_client_identity("postgresql://u@db/x?sslidentity=", "client certificates")]
    #[case::an_unknown_mode("postgresql://u@db/x?sslmode=bogus", "unsupported sslmode")]
    #[case::verification_without_a_ca(
        "postgresql://u@db/x?sslmode=verify-full",
        "names no CA bundle"
    )]
    #[case::an_option_that_is_not_a_setting("postgresql://u@db/x?options=foo", "cannot translate")]
    #[case::an_unclosed_quote("postgresql://u@db/x?options=-c%20a%3D%27x", "cannot translate")]
    fn a_url_pgbouncer_cannot_serve_is_refused(#[case] url: &str, #[case] reason: &str) {
        let refusal = Plan::new(url, &defaults())
            .err()
            .map(|error| error.to_string());

        assert!(
            refusal.as_deref().is_some_and(|text| text.contains(reason)),
            "{refusal:?}"
        );
    }
}
