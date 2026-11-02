//! Child-process helpers for crash-point tests (plan D10): reading a child's stdout until it
//! announces the point it stopped at.

use std::io::{BufRead, BufReader};
use std::process::ChildStdout;
use std::time::Duration;

use crate::SupportError;

/// Reads lines from `stdout` until one starts with `prefix`, for at most `timeout`. Returns every
/// line read (the matching one last) and the reader for later lines. The read runs on a blocking
/// thread; on a timeout that thread ends when the child's stdout closes (the caller kills it).
pub async fn wait_for_line(
    stdout: BufReader<ChildStdout>,
    prefix: &str,
    timeout: Duration,
) -> Result<(Vec<String>, BufReader<ChildStdout>), SupportError> {
    let wanted = prefix.to_owned();
    let read = tokio::task::spawn_blocking(move || read_until(stdout, &wanted));
    match tokio::time::timeout(timeout, read).await {
        Ok(Ok(found)) => found,
        Ok(Err(join)) => Err(SupportError::Command(format!(
            "stdout reader failed: {join}"
        ))),
        Err(_) => Err(SupportError::Timeout(format!(
            "no `{prefix}` line within {timeout:?}"
        ))),
    }
}

fn read_until(
    mut stdout: BufReader<ChildStdout>,
    prefix: &str,
) -> Result<(Vec<String>, BufReader<ChildStdout>), SupportError> {
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        if stdout.read_line(&mut line)? == 0 {
            return Err(SupportError::Command(format!(
                "stdout closed before a `{prefix}` line; read {lines:?}"
            )));
        }
        let line = line.trim_end().to_owned();
        let done = line.starts_with(prefix);
        lines.push(line);
        if done {
            return Ok((lines, stdout));
        }
    }
}
