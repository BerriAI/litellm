#![deny(warnings)]
#![forbid(unsafe_code)]
//! Seeds an empty `litellm_bench_*` database with the adr_007 §4 synthetic tenant dataset and
//! writes the k6 key lists. The database URL is never printed.

use std::process::ExitCode;

use litellm_test_suite::bench_dataset::{SEED_USAGE, SeedArgs, run_seed};

#[tokio::main]
async fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let args = match SeedArgs::parse(&flags) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("bench_seed: {err}\n{SEED_USAGE}");
            return ExitCode::from(2);
        }
    };
    match run_seed(&args).await {
        Ok(report) => {
            print!("{}", report.to_toml());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("bench_seed: {err}");
            ExitCode::FAILURE
        }
    }
}
