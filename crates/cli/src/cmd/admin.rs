use std::io::{BufRead as _, Write as _};

use clap::Subcommand;
use http::Method;
use serde_json::{Value, json};

use super::{Ctx, write_opts_with_key};
use crate::exit::CliError;

const KEK: &str = "/admin/v1/system/kek";
const INSTANCES: &str = "/admin/v1/system/instances";

#[derive(Debug, Subcommand)]
pub enum AdminCommand {
    /// The key encryption key (KEK) rotation.
    #[command(subcommand)]
    Kek(KekCommand),
}

#[derive(Debug, Subcommand)]
pub enum KekCommand {
    /// The rotation phase and the instances that loaded the key.
    Status,
    /// Start a rotation (rewrap).
    Rotate {
        /// Do not ask for confirmation.
        #[arg(long)]
        yes: bool,
    },
}

fn confirmed(yes: bool) -> Result<bool, CliError> {
    if yes {
        return Ok(true);
    }
    eprint!("Start a KEK rotation? Type `yes` to continue: ");
    std::io::stderr().flush()?;
    let mut answer = String::new();
    std::io::stdin().lock().read_line(&mut answer)?;
    Ok(answer.trim() == "yes")
}

pub async fn run(ctx: &Ctx, command: AdminCommand) -> Result<(), CliError> {
    let AdminCommand::Kek(command) = command;
    let client = ctx.admin_client().await?;
    match command {
        KekCommand::Status => {
            let (kek, _) = client.admin().get(KEK).await?;
            let (instances, _) = client.admin().get(INSTANCES).await?;
            ctx.print(&json!({"kek": kek, "instances": instances}))
        }
        KekCommand::Rotate { yes } => {
            if !confirmed(yes)? {
                return Err(CliError::usage("rotation cancelled"));
            }
            let (answer, _) = client
                .admin()
                .send(Method::POST, KEK, Some(&json!({})), &write_opts_with_key())
                .await?;
            if answer.get("phase").and_then(Value::as_str) == Some("waiting_for_instances") {
                eprintln!("The rotation waits for instances that have not loaded the new KEK:");
            }
            ctx.print(&answer)
        }
    }
}
