#![deny(warnings)]
#![forbid(unsafe_code)]
//! Measuring tool of the disaster-recovery drills: `timeline` (RTO input) and `ledger-check`
//! (RPO and reservation consistency). Exit code 0 means clean, 1 means findings or a failure and 2
//! means a usage error. Secrets are read from files and never printed.

use std::process::ExitCode;

use litellm_test_suite::drill_probe::{
    LedgerCheckArgs, TimelineArgs, USAGE, run_ledger_check, run_timeline,
};

#[tokio::main]
async fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = flags.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match command.as_str() {
        "timeline" => match TimelineArgs::parse(rest) {
            Ok(args) => match run_timeline(&args).await {
                Ok(rounds) => {
                    println!("rounds = {rounds}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("drill_probe: {err}");
                    ExitCode::FAILURE
                }
            },
            Err(err) => usage_error(&err),
        },
        "ledger-check" => match LedgerCheckArgs::parse(rest) {
            Ok(args) => match run_ledger_check(&args).await {
                Ok(findings) if findings.is_empty() => {
                    println!("findings = 0");
                    ExitCode::SUCCESS
                }
                Ok(findings) => {
                    for finding in &findings {
                        println!("{finding}");
                    }
                    println!("findings = {}", findings.len());
                    ExitCode::FAILURE
                }
                Err(err) => {
                    eprintln!("drill_probe: {err}");
                    ExitCode::FAILURE
                }
            },
            Err(err) => usage_error(&err),
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn usage_error(err: &litellm_test_suite::SupportError) -> ExitCode {
    eprintln!("drill_probe: {err}");
    ExitCode::from(2)
}
