#![deny(warnings)]
#![forbid(unsafe_code)]
//! SQL checks of the adr_007 gates (G9 `backlog`). Read-only. The database URL is never printed.

use std::process::ExitCode;

use litellm_test_suite::sql_checks::{BacklogArgs, USAGE, run_backlog};

#[tokio::main]
async fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let args = match BacklogArgs::parse(&flags) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("bench_sql_checks: {err}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run_backlog(&args).await {
        Ok(backlog) => {
            print!("{}", backlog.to_toml());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("bench_sql_checks: {err}");
            ExitCode::FAILURE
        }
    }
}
