#![deny(warnings)]
#![forbid(unsafe_code)]
//! G3 outbox ingress injector (adr_007 §4, plan rulings E-T31-2 ②, E-T31-3). Writes only to an
//! explicitly given `litellm_bench_<suffix>` database and exits 1 when it keeps under 99% of the
//! rate. The URL is never printed.

use std::process::ExitCode;

use litellm_test_suite::outbox_injector::run;
use xtask::bench_outbox::{OutboxArgs, TargetPolicy, USAGE};

#[tokio::main]
async fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let args = match OutboxArgs::parse(&flags) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("bench_outbox: {err}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let report = match run(&args, TargetPolicy::BenchDatabase).await {
        Ok(report) => report,
        Err(err) => {
            eprintln!("bench_outbox: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "bench_outbox: {} events into `{}` in {:.3} s",
        report.inserted,
        report.database,
        report.elapsed.as_secs_f64()
    );
    if report.kept_rate(args.rate, args.duration) {
        return ExitCode::SUCCESS;
    }
    eprintln!("bench_outbox: fell below 99% of {} events/s", args.rate);
    ExitCode::FAILURE
}
