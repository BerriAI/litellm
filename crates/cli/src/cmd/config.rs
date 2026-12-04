use clap::Subcommand;
use serde_json::{Value, json};

use super::Ctx;
use crate::exit::CliError;
use crate::store::CONFIG_KEYS;

#[derive(Debug, Subcommand)]
pub enum ConfigCommand {
    /// Print one setting, or all of them.
    Get { key: Option<String> },
    /// Set a setting (base_url, ca_bundle, default_model, team_id).
    Set { key: String, value: String },
    /// Remove a setting.
    Unset { key: String },
}

pub fn run(ctx: &Ctx, command: ConfigCommand) -> Result<(), CliError> {
    match command {
        ConfigCommand::Get { key: Some(key) } => {
            let value = ctx.profile.get(&key)?;
            ctx.print(&json!({ key: value }))
        }
        ConfigCommand::Get { key: None } => {
            let mut all = serde_json::Map::new();
            for key in CONFIG_KEYS {
                all.insert(key.to_owned(), json!(ctx.profile.get(key)?));
            }
            ctx.print(&Value::Object(all))
        }
        ConfigCommand::Set { key, value } => {
            ctx.config
                .update(&ctx.profile_name, |p| p.set(&key, Some(&value)))?;
            Ok(())
        }
        ConfigCommand::Unset { key } => {
            ctx.config
                .update(&ctx.profile_name, |p| p.set(&key, None))?;
            Ok(())
        }
    }
}
