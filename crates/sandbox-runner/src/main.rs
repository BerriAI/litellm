#![deny(warnings)]
#![forbid(unsafe_code)]
//! The sandbox-runner binary: `sandbox-runner --config <path>`, plus the hidden
//! `exec-limited` helper the local backend re-executes.

use std::process::ExitCode;

use litellm_sandbox_runner::backend::limits_helper::{self, SUBCOMMAND};
use litellm_sandbox_runner::config::RunnerConfig;
use litellm_sandbox_runner::server::start;

fn config_path(args: &[String]) -> Option<&str> {
    match args {
        [flag, path] if flag == "--config" => Some(path),
        _ => None,
    }
}

#[tokio::main]
async fn run(path: &str) -> ExitCode {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("cannot read the configuration: {e}");
            return ExitCode::from(2);
        }
    };
    let config = match RunnerConfig::parse(&text) {
        Ok(config) => config,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();
    let handle = match start(config).await {
        Ok(handle) => handle,
        Err(e) => {
            tracing::error!(error = %e, "the runner could not start");
            return ExitCode::from(1);
        }
    };
    tracing::info!(addr = %handle.addr, "sandbox runner listening");
    if let Err(e) = tokio::signal::ctrl_c().await {
        tracing::error!(error = %e, "cannot wait for the stop signal");
    }
    handle.shutdown().await;
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some(SUBCOMMAND) {
        let rest = args.get(1..).unwrap_or_default();
        return u8::try_from(limits_helper::run(rest)).map_or(ExitCode::from(70), ExitCode::from);
    }
    match config_path(&args) {
        Some(path) => run(path),
        None => {
            eprintln!("usage: sandbox-runner --config <path>");
            ExitCode::from(64)
        }
    }
}
