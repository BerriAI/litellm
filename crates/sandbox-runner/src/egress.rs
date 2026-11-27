//! The runner's egress proxy for container backends without per-instance FQDN policy: HTTP
//! CONNECT only, exact host and port from the instance's allowlist, and every resolved address is
//! checked against the always-denied set before connecting to that very address.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::sandbox::egress::{EgressPolicy, ip_always_denied};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

const MAX_REQUEST_LINE: u64 = 4096;
const MAX_HEADER_LINES: usize = 64;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

pub fn parse_connect_authority(authority: &str) -> Option<(String, u16)> {
    let (host, port) = authority.rsplit_once(':')?;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let port = port.parse::<u16>().ok()?;
    (!host.is_empty() && port != 0).then(|| (host.to_owned(), port))
}

async fn refuse(stream: &mut TcpStream, status: &str) {
    let reply = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    if stream.write_all(reply.as_bytes()).await.is_err() {
        tracing::debug!("egress proxy client went away before the refusal");
    }
}

async fn read_connect(stream: &mut TcpStream) -> Option<(String, u16)> {
    let (read_half, _) = stream.split();
    let mut reader = BufReader::new(read_half).take(MAX_REQUEST_LINE);
    let mut line = String::new();
    reader.read_line(&mut line).await.ok()?;
    let mut parts = line.split_whitespace();
    let (method, authority, version) = (parts.next()?, parts.next()?, parts.next()?);
    if method != "CONNECT" || !version.starts_with("HTTP/1.") || parts.next().is_some() {
        return None;
    }
    let target = parse_connect_authority(authority)?;
    for _ in 0..MAX_HEADER_LINES {
        reader.set_limit(MAX_REQUEST_LINE);
        let mut header = String::new();
        reader.read_line(&mut header).await.ok()?;
        if header == "\r\n" || header == "\n" {
            return Some(target);
        }
        if header.is_empty() {
            return None;
        }
    }
    None
}

async fn connect_checked(host: &str, port: u16) -> Option<TcpStream> {
    let addrs = tokio::net::lookup_host((host, port)).await.ok()?;
    for addr in addrs {
        if ip_always_denied(addr.ip()) {
            continue;
        }
        if let Ok(Ok(stream)) =
            tokio::time::timeout(CONNECT_TIMEOUT, TcpStream::connect(addr)).await
        {
            return Some(stream);
        }
    }
    None
}

async fn handle(mut client: TcpStream, policy: Arc<EgressPolicy>) {
    let Some((host, port)) = read_connect(&mut client).await else {
        refuse(&mut client, "400 Bad Request").await;
        return;
    };
    if !policy.allows(&host, port) {
        refuse(&mut client, "403 Forbidden").await;
        return;
    }
    let Some(mut upstream) = connect_checked(&host, port).await else {
        refuse(&mut client, "502 Bad Gateway").await;
        return;
    };
    if client
        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        .await
        .is_err()
    {
        return;
    }
    if let Err(e) = tokio::io::copy_bidirectional(&mut client, &mut upstream).await {
        tracing::debug!(kind = ?e.kind(), "egress tunnel ended with an error");
    }
}

/// Serves CONNECT requests on `listener` until `stop` is cancelled.
pub async fn serve_proxy(
    listener: TcpListener,
    policy: Arc<EgressPolicy>,
    stop: CancellationToken,
) {
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    tokio::spawn(handle(stream, Arc::clone(&policy)));
                }
                Err(e) => tracing::warn!(kind = ?e.kind(), "egress proxy accept failed"),
            },
        }
    }
}
