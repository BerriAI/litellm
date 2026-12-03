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
    /// Start a rotation (rewrap) to another KEK of the servers' `[[kek]]` configuration.
    Rotate {
        /// The id of the KEK to rotate to.
        #[arg(long)]
        target: String,
        /// Do not ask for confirmation.
        #[arg(long)]
        yes: bool,
    },
}

/// The instances of a `GET system/kek` answer that have not loaded the KEK `target`.
fn instances_without(kek: &Value, target: &str) -> Vec<String> {
    kek.get("instances")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|instance| {
            !instance
                .get("kek_ids")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .any(|id| id.as_str() == Some(target))
        })
        .filter_map(|instance| instance.get("instance_id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect()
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
        KekCommand::Rotate { target, yes } => {
            if !confirmed(yes)? {
                return Err(CliError::usage("rotation cancelled"));
            }
            let body = json!({"target_kek_id": target});
            let (answer, _) = client
                .admin()
                .send(Method::POST, KEK, Some(&body), &write_opts_with_key())
                .await?;
            if answer.get("phase").and_then(Value::as_str) == Some("waiting_for_instances") {
                eprintln!("The rotation waits for instances that have not loaded the new KEK:");
                let (kek, _) = client.admin().get(KEK).await?;
                for instance in instances_without(&kek, &target) {
                    eprintln!("  {instance}");
                }
            }
            ctx.print(&answer)
        }
    }
}
