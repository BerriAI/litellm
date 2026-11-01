#![deny(warnings)]
#![forbid(unsafe_code)]
//! `cargo xtask <subcommand>` entry point.

use std::process::ExitCode;

use xtask::XtaskError;
use xtask::db::{DbKind, reset, sqlx_prepare, target_from_env};
use xtask::deps::{CrateGraph, cargo_metadata, check};
use xtask::repo::{FileSet, list_files, workspace_root};
use xtask::zero_python::{PythonHit, scan};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("zero-python") => zero_python_command(args.get(1..).unwrap_or_default()),
        Some("deps") => deps_command(args.get(1..).unwrap_or_default()),
        Some("db-reset") => db_reset_command(args.get(1..).unwrap_or_default()),
        Some("sqlx-prepare") => sqlx_prepare_command(args.get(1..).unwrap_or_default()),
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

fn db_reset_command(flags: &[String]) -> ExitCode {
    let kind = match flags {
        [kind] if kind == "dev" => DbKind::Dev,
        [kind] if kind == "tpl" => DbKind::Template,
        _ => {
            eprintln!("usage: xtask db-reset <dev|tpl>");
            return ExitCode::from(2);
        }
    };
    finish("db-reset", run_db_reset(&kind))
}

fn run_db_reset(kind: &DbKind) -> Result<(), XtaskError> {
    let root = workspace_root()?;
    reset(&root, &target_from_env(&root, kind)?)
}

fn sqlx_prepare_command(flags: &[String]) -> ExitCode {
    let check = match flags {
        [] => false,
        [flag] if flag == "--check" => true,
        _ => {
            eprintln!("usage: xtask sqlx-prepare [--check]");
            return ExitCode::from(2);
        }
    };
    finish(
        "sqlx-prepare",
        workspace_root().and_then(|root| sqlx_prepare(&root, check)),
    )
}

fn finish(command: &str, result: Result<(), XtaskError>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask {command}: {err}");
            ExitCode::from(1)
        }
    }
}
