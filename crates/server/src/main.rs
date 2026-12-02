#![deny(warnings)]
#![forbid(unsafe_code)]
//! `litellm-server`: command line dispatch and the tokio runtime; the gateway is assembled in
//! [`startup`].

mod cli;
mod config;
mod console_assets;
mod guardrail_registry_gen;
mod hot_reload;
mod identity_wiring;
mod mcp_adapters;
mod mcp_gateway;
mod mcp_wiring;
mod models_wiring;
mod ops_wiring;
mod p4_wiring;
mod p8_wiring;
mod p9_wiring;
mod passthrough_wiring;
mod pricing_wiring;
mod probe;
mod providers;
mod registry_gen;
mod signals;
mod startup;

use std::future::Future;
use std::process::ExitCode;

use clap::Parser;
use litellm_infra_postgres::schema::SCHEMA_SHA256;

use crate::cli::{Cli, Command, DbAction, OpenapiDocument};

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::SchemaHash) => {
            println!("{SCHEMA_SHA256}");
            ExitCode::SUCCESS
        }
        Some(Command::Openapi { document }) => {
            let rendered = match document {
                OpenapiDocument::Admin => litellm_api_http::admin::openapi::admin_document(),
                OpenapiDocument::DataPlane => {
                    litellm_api_http::data_plane_openapi::data_plane_document()
                }
            };
            match rendered {
                Ok(text) => {
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("cannot render the OpenAPI document: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(Command::BillingImport { file, actor }) => {
            block_on(startup::billing_import(&cli.config, &file, &actor))
        }
        Some(Command::Db {
            action: DbAction::Init,
        }) => block_on(startup::db_init(&cli.config)),
        Some(Command::Healthcheck { ready }) => block_on(probe::healthcheck(&cli.config, ready)),
        Some(Command::Drain) => block_on(probe::drain(&cli.config)),
        Some(Command::RestoreGate { file, actor }) => {
            match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime.block_on(startup::restore_gate(&cli.config, &file, &actor)),
                Err(error) => {
                    eprintln!("cannot start the async runtime: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(Command::CheckConfig { file, seed }) => startup::check_config(&file, seed.as_deref()),
        None => block_on(startup::run(&cli.config, cli.role)),
    }
}

/// Runs `future` to completion on a multi-threaded tokio runtime.
fn block_on(future: impl Future<Output = ExitCode>) -> ExitCode {
    match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime.block_on(future),
        Err(error) => {
            eprintln!("cannot start the async runtime: {error}");
            ExitCode::FAILURE
        }
    }
}
