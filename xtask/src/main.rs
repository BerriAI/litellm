#![deny(warnings)]
#![forbid(unsafe_code)]
//! `cargo xtask <subcommand>` entry point.

use std::process::ExitCode;

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some(name) => {
            eprintln!("xtask: unknown subcommand `{name}`");
            ExitCode::from(2)
        }
        None => {
            eprintln!("xtask: missing subcommand");
            ExitCode::from(2)
        }
    }
}
