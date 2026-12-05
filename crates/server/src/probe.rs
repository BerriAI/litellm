//! The `healthcheck` and `drain` subcommands: probes an image without a shell or curl can run
//! (Docker `HEALTHCHECK`, compose, a pre-stop hook). They read only the `[server]` table of the
//! configuration file, so they need no database, Redis or KEK, and talk to the instance over the
//! loopback address with a minimal HTTP/1.1 request.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use litellm_domain::secret_ref::{SecretField, SecretRef};
use litellm_infra_secrets::backends::{env, file};
use litellm_util::secret::SecretValue;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::config::{ServerSection, load_server_section};
use crate::startup::Exit;

const LIVE_PATH: &str = "/health/live";
const READY_PATH: &str = "/health/ready";
const DRAIN_PATH: &str = "/health/drain";
const DRAIN_TOKEN_HEADER: &str = "X-Drain-Token";

/// Total time a `healthcheck` may take.
const HEALTHCHECK_TIMEOUT: Duration = Duration::from_secs(3);
/// Client margin on top of the server's `drain_timeout`, which is how long `/health/drain` waits.
const DRAIN_MARGIN: Duration = Duration::from_secs(5);
/// Enough of the response to hold the status line.
const STATUS_LINE_BYTES: usize = 64;

/// `healthcheck [--ready]`: 0 when the instance answers 200, 1 otherwise, 2 for an unreadable
/// `[server]` table. Prints nothing from the response.
pub(crate) async fn healthcheck(config: &Path, ready: bool) -> ExitCode {
    let server = match load_server_section(config) {
        Ok(server) => server,
        Err(error) => {
            eprintln!("{error}");
            return Exit::Config.code();
        }
    };
    let path = if ready { READY_PATH } else { LIVE_PATH };
    match get(loopback(server.listen), path, None, HEALTHCHECK_TIMEOUT).await {
        Ok(200) => ExitCode::SUCCESS,
        Ok(status) => {
            eprintln!("{path} answered {status}");
            Exit::Other.code()
        }
        Err(error) => {
            eprintln!("{path} is not reachable: {error}");
            Exit::Other.code()
        }
    }
}

/// `drain`: asks the instance to stop taking new work and waits for the work in flight. 0 when it
/// answers 200, 1 for any other answer or no answer, 2 when the token cannot be obtained. The
/// token is `server.drain_token` of the file: inline or `secret://env/<VAR>`; it is never printed.
pub(crate) async fn drain(config: &Path) -> ExitCode {
    let server = match load_server_section(config) {
        Ok(server) => server,
        Err(error) => {
            eprintln!("{error}");
            return Exit::Config.code();
        }
    };
    let token = match drain_token(&server) {
        Ok(token) => token,
        Err(reason) => {
            eprintln!("{reason}");
            return Exit::Config.code();
        }
    };
    let header = format!("{DRAIN_TOKEN_HEADER}: {}\r\n", token.expose());
    let timeout = server.drain_timeout + DRAIN_MARGIN;
    match get(loopback(server.listen), DRAIN_PATH, Some(&header), timeout).await {
        Ok(200) => ExitCode::SUCCESS,
        Ok(status) => {
            eprintln!("{DRAIN_PATH} answered {status}");
            Exit::Other.code()
        }
        Err(error) => {
            eprintln!("{DRAIN_PATH} is not reachable: {error}");
            Exit::Other.code()
        }
    }
}

fn drain_token(server: &ServerSection) -> Result<SecretValue, String> {
    match &server.drain_token {
        None => Err("server.drain_token is not configured".to_owned()),
        Some(SecretField::Inline(value)) => Ok(value.clone()),
        Some(SecretField::Reference(SecretRef::Env { var })) => {
            env::read(var).map_err(|error| format!("server.drain_token: {error}"))
        }
        Some(SecretField::Reference(SecretRef::File { path })) => {
            file::read(path).map_err(|error| format!("server.drain_token: {error}"))
        }
        Some(SecretField::Reference(_)) => Err(
            "server.drain_token: only an inline value, secret://env/<VAR> or secret://file/<path> is supported here"
                .to_owned(),
        ),
    }
}

/// The address to connect to for an instance that listens on `listen`: a wildcard address is
/// reached over loopback.
fn loopback(listen: SocketAddr) -> SocketAddr {
    let ip = match listen.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    SocketAddr::new(ip, listen.port())
}

/// Why a request got no status.
#[derive(Debug, thiserror::Error)]
enum ProbeError {
    #[error("no answer within {0:?}")]
    Timeout(Duration),
    #[error("connection failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("the answer is not an HTTP/1.1 status line")]
    BadStatusLine,
}

/// `GET path` with `Connection: close`; the status code of the answer. `extra_header` is a
/// complete header line ending in CRLF.
async fn get(
    addr: SocketAddr,
    path: &str,
    extra_header: Option<&str>,
    timeout: Duration,
) -> Result<u16, ProbeError> {
    tokio::time::timeout(timeout, request(addr, path, extra_header))
        .await
        .map_err(|_| ProbeError::Timeout(timeout))?
}

async fn request(
    addr: SocketAddr,
    path: &str,
    extra_header: Option<&str>,
) -> Result<u16, ProbeError> {
    let mut stream = TcpStream::connect(addr).await?;
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{}\r\n",
        extra_header.unwrap_or_default()
    );
    stream.write_all(request.as_bytes()).await?;
    let mut head = Vec::with_capacity(STATUS_LINE_BYTES);
    let mut chunk = [0u8; STATUS_LINE_BYTES];
    while head.len() < STATUS_LINE_BYTES && !head.contains(&b'\n') {
        let read = stream.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        head.extend_from_slice(chunk.get(..read).unwrap_or_default());
    }
    status_of(&head).ok_or(ProbeError::BadStatusLine)
}

/// The code of an `HTTP/1.x <code> ...` status line at the start of `head`.
fn status_of(head: &[u8]) -> Option<u16> {
    let line = head.split(|byte| *byte == b'\r' || *byte == b'\n').next()?;
    let line = std::str::from_utf8(line).ok()?;
    let mut parts = line.split(' ');
    parts
        .next()
        .filter(|version| version.starts_with("HTTP/1."))?;
    parts.next()?.parse().ok()
}
