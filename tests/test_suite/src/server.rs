//! `litellm-server` child processes (plan D29): the suite never links the server crate (§5.2), it
//! runs the binary built by `cargo build --profile release-fast -p litellm-server`.
//!
//! A [`ServerProcess`] only ever signals and kills its own child. Declare it after the
//! `TestDb` it uses, so that on drop (also during a panic) the child is killed and reaped before
//! the database is dropped.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::{SupportError, dist_dir, workspace_root};

const BINARY_NAME: &str = "litellm-server";
const CONFIG_FILE: &str = "litellm.toml";
const POLL: Duration = Duration::from_millis(50);
/// Upper bound of one probe request, so a hung server fails the poll instead of the test.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// The package `litellm-server` is built from.
const SERVER_PACKAGE: &str = "litellm-server";

/// The server binary next to this test executable (`<target>/release-fast/`), provided it is
/// not older than any source it is built from: the packages in [`server_source_dirs`],
/// `Cargo.toml`, `Cargo.lock` and `scripts/schema.sql`.
pub fn binary_path() -> Result<PathBuf, SupportError> {
    let exe = std::env::current_exe()?;
    // `<target>/<profile>/deps/test_suite-<hash>`
    let profile_dir = exe
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| SupportError::Command(format!("unexpected test binary path {exe:?}")))?;
    let binary = profile_dir.join(BINARY_NAME);
    let built = std::fs::metadata(&binary)
        .and_then(|meta| meta.modified())
        .map_err(|e| {
            SupportError::Command(format!(
                "{} is not available ({e}); run `cargo build --profile release-fast -p litellm-server`",
                binary.display()
            ))
        })?;
    let root = workspace_root();
    let mut newest: Option<(SystemTime, PathBuf)> = None;
    for dir in server_source_dirs()? {
        newest_file(dir, &mut newest)?;
    }
    for file in ["Cargo.toml", "Cargo.lock", "scripts/schema.sql"] {
        consider(&root.join(file), &mut newest)?;
    }
    match newest {
        Some((modified, newest_source)) if modified > built => {
            Err(SupportError::StaleServerBinary { newest_source })
        }
        _ => Ok(binary),
    }
}

/// The manifest directories of `litellm-server` and of every workspace package compiled into it
/// (normal and build dependencies, from `cargo metadata`), read once per test process. A crate
/// the server does not link, such as `litellm-client`, never makes the binary stale.
pub fn server_source_dirs() -> Result<&'static BTreeSet<PathBuf>, SupportError> {
    static DIRS: OnceLock<Result<BTreeSet<PathBuf>, String>> = OnceLock::new();
    DIRS.get_or_init(|| {
        let metadata =
            ::xtask::deps::cargo_metadata(&workspace_root()).map_err(|e| e.to_string())?;
        ::xtask::deps::linked_source_dirs(&metadata, SERVER_PACKAGE).map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| SupportError::Command(format!("{SERVER_PACKAGE} sources: {e}")))
}

fn newest_file(dir: &Path, newest: &mut Option<(SystemTime, PathBuf)>) -> Result<(), SupportError> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            newest_file(&path, newest)?;
        } else {
            consider(&path, newest)?;
        }
    }
    Ok(())
}

fn consider(path: &Path, newest: &mut Option<(SystemTime, PathBuf)>) -> Result<(), SupportError> {
    let modified = std::fs::metadata(path)?.modified()?;
    if newest.as_ref().is_none_or(|(at, _)| modified > *at) {
        *newest = Some((modified, path.to_owned()));
    }
    Ok(())
}

/// Runs the binary to completion with exactly `env` (no inherited variables), for the
/// subcommands that do not serve (`check-config`, `schema-hash`).
pub fn run(args: &[&str], env: &[(&str, &str)]) -> Result<Output, SupportError> {
    Ok(Command::new(binary_path()?)
        .args(args)
        .env_clear()
        .envs(env.iter().copied())
        .stdin(Stdio::null())
        .output()?)
}

/// A free loopback port: bound to `127.0.0.1:0` and released again.
pub fn free_port() -> Result<u16, SupportError> {
    Ok(TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port())
}

/// One running server, its config file in `dist/test_suite/<case>/` and its captured output.
#[derive(Debug)]
pub struct ServerProcess {
    child: Child,
    port: u16,
    metrics_port: u16,
    config_path: PathBuf,
    stdout: Arc<Mutex<Vec<String>>>,
    stderr: Arc<Mutex<Vec<String>>>,
    readers: Vec<JoinHandle<()>>,
}

impl ServerProcess {
    /// Writes `config_toml` with `server.listen` set to a free loopback port and starts the
    /// binary with `--config <file>` followed by `args`, with exactly `env` as its environment.
    pub fn spawn(
        case: &str,
        config_toml: &str,
        args: &[&str],
        env: &[(&str, &str)],
    ) -> Result<ServerProcess, SupportError> {
        ServerProcess::spawn_binary(&binary_path()?, case, config_toml, args, env)
    }

    /// As [`ServerProcess::spawn`], with a given server binary (a previous release for rollback
    /// drills; no freshness check is made).
    pub fn spawn_binary(
        binary: &Path,
        case: &str,
        config_toml: &str,
        args: &[&str],
        env: &[(&str, &str)],
    ) -> Result<ServerProcess, SupportError> {
        let config_path = dist_dir(case)?.join(CONFIG_FILE);
        let mut config: toml::Table = toml::from_str(config_toml)
            .map_err(|e| SupportError::Fixture(format!("server config: {e}")))?;
        let server = config
            .entry("server")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let toml::Value::Table(server) = server else {
            return Err(SupportError::Fixture("`server` is not a table".to_owned()));
        };
        // A test whose config names the server's own address (`server.public_base_url` of an
        // authorization server) fixes the port itself; any other gets a free one.
        let port = match server
            .get("listen")
            .and_then(toml::Value::as_str)
            .and_then(|listen| listen.rsplit(':').next())
            .and_then(|port| port.parse().ok())
        {
            Some(port) => port,
            None => free_port()?,
        };
        server.insert(
            "listen".to_owned(),
            toml::Value::String(format!("127.0.0.1:{port}")),
        );
        let metrics_port = free_port()?;
        let telemetry = config
            .entry("telemetry")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let toml::Value::Table(telemetry) = telemetry else {
            return Err(SupportError::Fixture(
                "`telemetry` is not a table".to_owned(),
            ));
        };
        let metrics = telemetry
            .entry("metrics")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let toml::Value::Table(metrics) = metrics else {
            return Err(SupportError::Fixture(
                "`telemetry.metrics` is not a table".to_owned(),
            ));
        };
        metrics
            .entry("listen")
            .or_insert_with(|| toml::Value::String(format!("127.0.0.1:{metrics_port}")));
        let metrics_port = metrics
            .get("listen")
            .and_then(toml::Value::as_str)
            .and_then(|listen| listen.rsplit(':').next())
            .and_then(|port| port.parse().ok())
            .ok_or_else(|| {
                SupportError::Fixture("`telemetry.metrics.listen` has no port".to_owned())
            })?;
        let text = toml::to_string(&config)
            .map_err(|e| SupportError::Fixture(format!("server config: {e}")))?;
        std::fs::write(&config_path, text)?;
        let mut child = Command::new(binary)
            .arg("--config")
            .arg(&config_path)
            .args(args)
            .env_clear()
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdout = Arc::new(Mutex::new(Vec::new()));
        let stderr = Arc::new(Mutex::new(Vec::new()));
        let mut readers = Vec::new();
        if let Some(pipe) = child.stdout.take() {
            readers.push(collect(pipe, Arc::clone(&stdout)));
        }
        if let Some(pipe) = child.stderr.take() {
            readers.push(collect(pipe, Arc::clone(&stderr)));
        }
        Ok(ServerProcess {
            child,
            port,
            metrics_port,
            config_path,
            stdout,
            stderr,
            readers,
        })
    }

    /// `http://127.0.0.1:<port>`.
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    /// The port of `telemetry.metrics.listen` (a free loopback port unless the config sets one).
    pub fn metrics_port(&self) -> u16 {
        self.metrics_port
    }

    /// The config file the server was started with; tests rewrite it to exercise hot reload.
    pub fn config_path(&self) -> &Path {
        &self.config_path
    }

    /// Every stdout line so far, parsed as JSON; a line that is not JSON becomes a string.
    pub fn log_lines(&self) -> Vec<Value> {
        lock(&self.stdout)
            .iter()
            .map(|line| serde_json::from_str(line).unwrap_or_else(|_| Value::String(line.clone())))
            .collect()
    }

    /// Everything the child wrote so far, stdout then stderr.
    pub fn output_text(&self) -> String {
        let mut text = lock(&self.stdout).join("\n");
        text.push('\n');
        text.push_str(&lock(&self.stderr).join("\n"));
        text
    }

    /// The first log line matching `pred`, waiting up to `timeout` for it.
    pub async fn wait_for_log(
        &self,
        pred: impl Fn(&Value) -> bool,
        timeout: Duration,
    ) -> Result<Value, SupportError> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(line) = self.log_lines().into_iter().find(|line| pred(line)) {
                return Ok(line);
            }
            if Instant::now() >= deadline {
                return Err(SupportError::Timeout(format!(
                    "no matching log line within {timeout:?}; output:\n{}",
                    self.output_text()
                )));
            }
            tokio::time::sleep(POLL).await;
        }
    }

    /// Polls `/health/ready` until it answers 200.
    pub async fn wait_ready(&self, timeout: Duration) -> Result<(), SupportError> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok((200, _)) = self.get("/health/ready").await {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(SupportError::Timeout(format!(
                    "not ready within {timeout:?}; output:\n{}",
                    self.output_text()
                )));
            }
            tokio::time::sleep(POLL).await;
        }
    }

    /// `GET <path>` over a fresh connection: status code and body.
    pub async fn get(&self, path: &str) -> Result<(u16, String), SupportError> {
        get_on(self.port, path, &[]).await
    }

    /// `GET <path>` over a fresh connection: status code, the response head (status line and
    /// header lines, one per line) and body.
    pub async fn get_with_head(&self, path: &str) -> Result<(u16, String, String), SupportError> {
        tokio::time::timeout(REQUEST_TIMEOUT, http_get_head(self.port, path, &[]))
            .await
            .map_err(|_| SupportError::Timeout(format!("GET {path} timed out")))?
    }

    /// `GET <path>` on the metrics port, with the given request headers.
    pub async fn get_metrics(
        &self,
        path: &str,
        headers: &[(&str, &str)],
    ) -> Result<(u16, String), SupportError> {
        get_on(self.metrics_port, path, headers).await
    }

    /// Sends `SIGTERM` to this child only.
    pub fn sigterm(&self) -> Result<(), SupportError> {
        let status = Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()?;
        if status.success() {
            Ok(())
        } else {
            Err(SupportError::Command(format!(
                "kill -TERM failed: {status}"
            )))
        }
    }

    /// Sends `SIGKILL` to this child only and reaps it: the process dies without running any
    /// shutdown step, as in a crash or an OOM kill.
    pub fn sigkill(&mut self) -> Result<ExitStatus, SupportError> {
        self.child.kill()?;
        Ok(self.child.wait()?)
    }

    /// The process id of this child.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Waits up to `timeout` for the child to exit.
    pub async fn wait_exit(&mut self, timeout: Duration) -> Result<ExitStatus, SupportError> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.child.try_wait()? {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                return Err(SupportError::Timeout(format!(
                    "process did not exit within {timeout:?}; output:\n{}",
                    self.output_text()
                )));
            }
            tokio::time::sleep(POLL).await;
        }
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        match self.child.try_wait() {
            Ok(Some(_)) => {}
            _ => {
                if let Err(error) = self.child.kill() {
                    eprintln!("failed to kill server child {}: {error}", self.child.id());
                }
                if let Err(error) = self.child.wait() {
                    eprintln!("failed to reap server child {}: {error}", self.child.id());
                }
            }
        }
        for reader in self.readers.drain(..) {
            if reader.join().is_err() {
                eprintln!("server output reader panicked");
            }
        }
    }
}

fn lock(lines: &Mutex<Vec<String>>) -> std::sync::MutexGuard<'_, Vec<String>> {
    lines.lock().unwrap_or_else(PoisonError::into_inner)
}

fn collect(pipe: impl Read + Send + 'static, sink: Arc<Mutex<Vec<String>>>) -> JoinHandle<()> {
    std::thread::spawn(move || {
        for line in BufReader::new(pipe).lines() {
            match line {
                Ok(line) => lock(&sink).push(line),
                Err(_) => return,
            }
        }
    })
}

async fn get_on(
    port: u16,
    path: &str,
    headers: &[(&str, &str)],
) -> Result<(u16, String), SupportError> {
    tokio::time::timeout(REQUEST_TIMEOUT, http_get(port, path, headers))
        .await
        .map_err(|_| SupportError::Timeout(format!("GET {path} timed out")))?
}

async fn http_get(
    port: u16,
    path: &str,
    headers: &[(&str, &str)],
) -> Result<(u16, String), SupportError> {
    http_get_head(port, path, headers)
        .await
        .map(|(status, _, body)| (status, body))
}

/// Like [`http_get`], with the response head (status line and header lines) as well.
async fn http_get_head(
    port: u16,
    path: &str,
    headers: &[(&str, &str)],
) -> Result<(u16, String, String), SupportError> {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
    let extra: String = headers
        .iter()
        .map(|(name, value)| format!("{name}: {value}\r\n"))
        .collect();
    let request =
        format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{extra}Connection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8_lossy(&raw);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| SupportError::Command(format!("malformed response to GET {path}")))?;
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| SupportError::Command(format!("malformed status line for GET {path}")))?;
    Ok((status, head.to_owned(), body.to_owned()))
}

/// Writes `text` to `path` through a temporary file and a rename, so a polling reader never
/// sees a partial file.
pub fn replace_file(path: &Path, text: &str) -> Result<(), SupportError> {
    let tmp = path.with_extension("tmp");
    let mut file = std::fs::File::create(&tmp)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Several `litellm-server` children that share one configuration, environment, database and
/// Redis namespace, each started in a directory of its own (`<case>_<n>`). A member is only ever
/// signalled through its own [`ServerProcess`], so a test kills nothing but the children it
/// started. Declare the group after the `TestDb` it uses.
#[derive(Debug)]
pub struct ServerGroup {
    case: String,
    config_toml: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    members: Vec<ServerProcess>,
}

impl ServerGroup {
    /// Starts `count` members with the same `config_toml`, `args` and exactly `env`.
    pub fn start(
        case: &str,
        count: usize,
        config_toml: &str,
        args: &[&str],
        env: &[(&str, &str)],
    ) -> Result<ServerGroup, SupportError> {
        let mut group = ServerGroup {
            case: case.to_owned(),
            config_toml: config_toml.to_owned(),
            args: args.iter().map(|arg| (*arg).to_owned()).collect(),
            env: env
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect(),
            members: Vec::with_capacity(count),
        };
        for _ in 0..count {
            group.add_member()?;
        }
        Ok(group)
    }

    /// Starts one more member (for example the replacement of a restarted one) and returns its
    /// index.
    pub fn add_member(&mut self) -> Result<usize, SupportError> {
        let index = self.members.len();
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let env: Vec<(&str, &str)> = self
            .env
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect();
        let member = ServerProcess::spawn(
            &format!("{}_{index}", self.case),
            &self.config_toml,
            &args,
            &env,
        )?;
        self.members.push(member);
        Ok(index)
    }

    /// The number of members started so far, killed ones included.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Whether no member was started.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// The member at `index`.
    pub fn member(&self, index: usize) -> Result<&ServerProcess, SupportError> {
        self.members
            .get(index)
            .ok_or_else(|| SupportError::Fixture(format!("no server member {index}")))
    }

    /// The member at `index`, for the calls that need `&mut` (`sigkill`, `wait_exit`).
    pub fn member_mut(&mut self, index: usize) -> Result<&mut ServerProcess, SupportError> {
        self.members
            .get_mut(index)
            .ok_or_else(|| SupportError::Fixture(format!("no server member {index}")))
    }

    /// Waits until the member at `index` answers `/health/ready`.
    pub async fn wait_ready(&self, index: usize, timeout: Duration) -> Result<(), SupportError> {
        self.member(index)?.wait_ready(timeout).await
    }

    /// Waits until every member answers `/health/ready`.
    pub async fn wait_all_ready(&self, timeout: Duration) -> Result<(), SupportError> {
        for member in &self.members {
            member.wait_ready(timeout).await?;
        }
        Ok(())
    }
}
