//! The hidden `exec-limited` subcommand: sets the resource limits of the instance on itself and
//! replaces itself with the target command. No `pre_exec` and no unsafe code.

use std::os::unix::process::CommandExt;
use std::process::Command;

use nix::sys::resource::{Resource, setrlimit};

pub const SUBCOMMAND: &str = "exec-limited";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimitArgs {
    pub cpu_secs: u64,
    pub address_space_bytes: u64,
    pub nproc: u64,
    pub nofile: u64,
    pub fsize_bytes: u64,
}

pub fn limit_flags(limits: &LimitArgs) -> Vec<String> {
    vec![
        format!("--cpu-secs={}", limits.cpu_secs),
        format!("--as-bytes={}", limits.address_space_bytes),
        format!("--nproc={}", limits.nproc),
        format!("--nofile={}", limits.nofile),
        format!("--fsize-bytes={}", limits.fsize_bytes),
    ]
}

fn flag(args: &[String], name: &str) -> Option<u64> {
    let prefix = format!("--{name}=");
    args.iter()
        .find_map(|a| a.strip_prefix(&prefix))
        .and_then(|v| v.parse().ok())
}

pub fn parse(args: &[String]) -> Option<(LimitArgs, Vec<String>)> {
    let split = args.iter().position(|a| a == "--")?;
    let (flags, rest) = args.split_at(split);
    let command = rest.get(1..)?;
    if command.is_empty() {
        return None;
    }
    Some((
        LimitArgs {
            cpu_secs: flag(flags, "cpu-secs")?,
            address_space_bytes: flag(flags, "as-bytes")?,
            nproc: flag(flags, "nproc")?,
            nofile: flag(flags, "nofile")?,
            fsize_bytes: flag(flags, "fsize-bytes")?,
        },
        command.to_vec(),
    ))
}

fn apply(limits: &LimitArgs) -> Result<(), nix::Error> {
    setrlimit(Resource::RLIMIT_CPU, limits.cpu_secs, limits.cpu_secs)?;
    setrlimit(Resource::RLIMIT_NOFILE, limits.nofile, limits.nofile)?;
    setrlimit(
        Resource::RLIMIT_FSIZE,
        limits.fsize_bytes,
        limits.fsize_bytes,
    )?;
    #[cfg(target_os = "linux")]
    {
        setrlimit(
            Resource::RLIMIT_AS,
            limits.address_space_bytes,
            limits.address_space_bytes,
        )?;
        setrlimit(Resource::RLIMIT_NPROC, limits.nproc, limits.nproc)?;
    }
    Ok(())
}

/// Never returns on success. The exit code is non-zero when the limits cannot be set or the
/// command cannot be executed, so the instance fails instead of running unlimited.
pub fn run(args: &[String]) -> i32 {
    let Some((limits, command)) = parse(args) else {
        eprintln!("exec-limited: bad arguments");
        return 64;
    };
    if let Err(e) = apply(&limits) {
        eprintln!("exec-limited: cannot set limits: {e}");
        return 70;
    }
    let Some((program, rest)) = command.split_first() else {
        return 64;
    };
    let error = Command::new(program).args(rest).exec();
    eprintln!("exec-limited: cannot execute: {error}");
    71
}
