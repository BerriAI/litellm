//! The adr_007 G7 memory sampler and the G8 startup probe. Both measure a process on the host
//! they run on, so the report only means something on the adr_007 §2 topology.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use url::Url;

use crate::XtaskError;

const READY_POLL: Duration = Duration::from_millis(10);
const READY_TIMEOUT: Duration = Duration::from_secs(60);
const IO_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RssReport {
    pub samples: usize,
    pub max_rss_bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StartupReport {
    pub seconds: Vec<f64>,
    pub max_s: f64,
}

fn probe_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(format!("host probe: {message}"))
}

pub fn parse_vmrss_bytes(status: &str) -> Result<u64, XtaskError> {
    let line = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .ok_or_else(|| probe_error("no VmRSS line in the process status"))?;
    let kib: u64 = line
        .split_whitespace()
        .nth(1)
        .and_then(|number| number.parse().ok())
        .ok_or_else(|| probe_error(format!("unreadable VmRSS line `{line}`")))?;
    kib.checked_mul(1024)
        .ok_or_else(|| probe_error("VmRSS overflows u64"))
}

fn read_rss(pid: u32) -> Result<u64, XtaskError> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status"))
        .map_err(|err| probe_error(format!("cannot read /proc/{pid}/status: {err}")))?;
    parse_vmrss_bytes(&status)
}

pub fn rss_samples(
    pid: u32,
    settle: Duration,
    window: Duration,
    every: Duration,
) -> Result<RssReport, XtaskError> {
    if !cfg!(target_os = "linux") {
        return Err(probe_error(
            "the RSS sampler reads /proc and only runs on Linux",
        ));
    }
    read_rss(pid)?;
    std::thread::sleep(settle);
    let started = Instant::now();
    let mut samples = 0usize;
    let mut max_rss_bytes = 0u64;
    loop {
        max_rss_bytes = max_rss_bytes.max(read_rss(pid)?);
        samples += 1;
        if started.elapsed() >= window {
            break;
        }
        std::thread::sleep(every);
    }
    Ok(RssReport {
        samples,
        max_rss_bytes,
    })
}

fn ready(url: &Url) -> bool {
    let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect((host, port)) else {
        return false;
    };
    if stream.set_read_timeout(Some(IO_TIMEOUT)).is_err()
        || stream.set_write_timeout(Some(IO_TIMEOUT)).is_err()
    {
        return false;
    }
    let request = format!(
        "GET {} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n",
        url.path()
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut head = [0u8; 16];
    let mut read = 0usize;
    while let Some(slot) = head.get_mut(read..) {
        match stream.read(slot) {
            Ok(0) | Err(_) => break,
            Ok(count) => read += count,
        }
        if read >= 12 {
            break;
        }
    }
    head.get(..read).is_some_and(|bytes| {
        bytes.starts_with(b"HTTP/1.1 200") || bytes.starts_with(b"HTTP/1.0 200")
    })
}

fn time_to_ready(bin: &Path, args: &[String], url: &Url) -> Result<f64, XtaskError> {
    let started = Instant::now();
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let outcome = loop {
        if ready(url) {
            break Ok(started.elapsed().as_secs_f64());
        }
        if let Some(status) = child.try_wait()? {
            break Err(probe_error(format!(
                "the process exited before it was ready: {status}"
            )));
        }
        if started.elapsed() > READY_TIMEOUT {
            break Err(probe_error("the process was not ready within 60 s"));
        }
        std::thread::sleep(READY_POLL);
    };
    child.kill().or_else(|err| {
        if err.kind() == std::io::ErrorKind::InvalidInput {
            Ok(())
        } else {
            Err(err)
        }
    })?;
    child.wait()?;
    outcome
}

pub fn startup_runs(
    bin: &Path,
    args: &[String],
    ready_url: &str,
    runs: u32,
) -> Result<StartupReport, XtaskError> {
    if runs == 0 {
        return Err(probe_error("at least one run is required"));
    }
    let url = Url::parse(ready_url)?;
    let seconds = (0..runs)
        .map(|_| time_to_ready(bin, args, &url))
        .collect::<Result<Vec<_>, _>>()?;
    let max_s = seconds.iter().copied().fold(0.0, f64::max);
    Ok(StartupReport { seconds, max_s })
}
