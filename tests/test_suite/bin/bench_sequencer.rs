#![deny(warnings)]
#![forbid(unsafe_code)]
//! G6 outbox sequencer driver (adr_007 G6, plan D31). Prefills and drains `event_outbox` of an
//! explicitly given `litellm_bench_<suffix>` database and prints the per-batch timings of the
//! sequencing transaction. The URL is never printed.

use std::process::ExitCode;

use litellm_test_suite::sequencer_bench::run;
use xtask::bench_outbox::TargetPolicy;
use xtask::bench_sequencer::{SequencerArgs, USAGE};

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let args = match SequencerArgs::parse(&flags) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("bench_sequencer: {err}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args, TargetPolicy::BenchDatabase).await {
        Ok(report) => {
            print!("{}", report.render());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("bench_sequencer: {err}");
            ExitCode::FAILURE
        }
    }
}
