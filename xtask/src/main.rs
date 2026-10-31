#![deny(warnings)]
#![forbid(unsafe_code)]
//! `cargo xtask <subcommand>` entry point.

use std::process::ExitCode;

use xtask::XtaskError;
use xtask::deps::{CrateGraph, cargo_metadata, check};
use xtask::repo::{FileSet, list_files, workspace_root};
use xtask::zero_python::{PythonHit, scan};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("zero-python") => zero_python_command(args.get(1..).unwrap_or_default()),
        Some("deps") => deps_command(args.get(1..).unwrap_or_default()),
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

fn zero_python_command(flags: &[String]) -> ExitCode {
    let set = match flags {
        [] => FileSet::Tracked,
        [flag] if flag == "--staged" => FileSet::Staged,
        _ => {
            eprintln!("usage: xtask zero-python [--staged]");
            return ExitCode::from(2);
        }
    };
    match run_zero_python(set) {
        Ok(hits) if hits.is_empty() => ExitCode::SUCCESS,
        Ok(hits) => {
            for hit in &hits {
                let reasons: Vec<String> = hit.reasons.iter().map(ToString::to_string).collect();
                println!("{}: {}", hit.path.display(), reasons.join("; "));
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask zero-python: {err}");
            ExitCode::from(2)
        }
    }
}

fn run_zero_python(set: FileSet) -> Result<Vec<PythonHit>, XtaskError> {
    let root = workspace_root()?;
    let files = list_files(&root, set)?;
    scan(&root, &files)
}

fn deps_command(flags: &[String]) -> ExitCode {
    if !flags.is_empty() {
        eprintln!("usage: xtask deps");
        return ExitCode::from(2);
    }
    match run_deps() {
        Ok(violations) if violations.is_empty() => ExitCode::SUCCESS,
        Ok(violations) => {
            for violation in &violations {
                println!("{violation}");
            }
            ExitCode::from(1)
        }
        Err(err) => {
            eprintln!("xtask deps: {err}");
            ExitCode::from(2)
        }
    }
}

fn run_deps() -> Result<Vec<xtask::deps::Violation>, XtaskError> {
    let root = workspace_root()?;
    let graph = CrateGraph::from_metadata(&cargo_metadata(&root)?)?;
    Ok(check(&graph))
}
