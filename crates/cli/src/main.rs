#![deny(warnings)]
#![forbid(unsafe_code)]

use std::process::ExitCode;

use clap::Parser as _;
use litellm_cli::cmd::{Cli, run};
use litellm_cli::exit::CliExit;
use litellm_cli::store::ProcessEnv;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => {
            let code = if error.use_stderr() {
                CliExit::Usage
            } else {
                CliExit::Ok
            };
            if error.print().is_err() {
                return ExitCode::from(CliExit::Other as u8);
            }
            return ExitCode::from(code as u8);
        }
    };
    match run(cli, Box::new(ProcessEnv)).await {
        Ok(()) => ExitCode::from(CliExit::Ok as u8),
        Err(error) => {
            if !error.message.is_empty() {
                eprintln!("litellm: {error}");
            }
            ExitCode::from(error.child_code.unwrap_or(error.exit as u8))
        }
    }
}
