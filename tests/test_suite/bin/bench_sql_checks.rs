#![deny(warnings)]
#![forbid(unsafe_code)]
//! SQL checks and seeds of the adr_007 gates (G5 `seed-async-jobs` and `async-minute-buckets`, G6c
//! `outbox-lag`, G9 `backlog`). The database URL is never printed.

use std::process::ExitCode;

use litellm_test_suite::async_job_seed::{SEED_JOBS_USAGE, SeedJobsArgs, run_seed_jobs};
use litellm_test_suite::sql_checks::{
    BacklogArgs, MINUTE_BUCKETS_USAGE, MinuteBucketsArgs, OUTBOX_LAG_USAGE, OutboxLagArgs, USAGE,
    run_backlog, run_minute_buckets, run_outbox_lag,
};

async fn run(flags: &[String]) -> ExitCode {
    match flags.first().map(String::as_str) {
        Some("seed-async-jobs") => {
            let args = match SeedJobsArgs::parse(flags.get(1..).unwrap_or_default()) {
                Ok(args) => args,
                Err(err) => {
                    eprintln!("bench_sql_checks: {err}\n{SEED_JOBS_USAGE}");
                    return ExitCode::from(2);
                }
            };
            match run_seed_jobs(&args).await {
                Ok(report) => {
                    print!("{}", report.to_toml());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("bench_sql_checks: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("outbox-lag") => {
            let args = match OutboxLagArgs::parse(flags) {
                Ok(args) => args,
                Err(err) => {
                    eprintln!("bench_sql_checks: {err}\n{OUTBOX_LAG_USAGE}");
                    return ExitCode::from(2);
                }
            };
            match run_outbox_lag(&args).await {
                Ok(lag) => {
                    print!("{}", lag.to_toml());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("bench_sql_checks: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("async-minute-buckets") => {
            let args = match MinuteBucketsArgs::parse(flags) {
                Ok(args) => args,
                Err(err) => {
                    eprintln!("bench_sql_checks: {err}\n{MINUTE_BUCKETS_USAGE}");
                    return ExitCode::from(2);
                }
            };
            match run_minute_buckets(&args).await {
                Ok(buckets) => {
                    print!("{}", buckets.to_toml());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("bench_sql_checks: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            let args = match BacklogArgs::parse(flags) {
                Ok(args) => args,
                Err(err) => {
                    eprintln!(
                        "bench_sql_checks: {err}\n{USAGE}\n{OUTBOX_LAG_USAGE}\n{MINUTE_BUCKETS_USAGE}\n{SEED_JOBS_USAGE}"
                    );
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
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    run(&flags).await
}
