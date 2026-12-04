use clap::Subcommand;
use futures_util::TryStreamExt as _;
use http::Method;
use litellm_client::{WriteOptions, encode_path};
use serde_json::{Map, Value, json};

use super::{Ctx, read_json_source, write_opts_with_key};
use crate::exit::CliError;

const PROFILES: &str = "/admin/v1/router-profiles";
const VALIDATE: &str = "/admin/v1/router-profiles/validate";

#[derive(Debug, Subcommand)]
pub enum AutorouteCommand {
    /// Create or update a router profile on the gateway, then use it with `litellm up --model
    /// <name>`. There is no `start` or `stop`: the gateway runs the router (it needs PostgreSQL
    /// and Redis), so nothing is started on this machine.
    Configure {
        /// The profile name; calling this again with the same name updates that profile.
        name: String,
        /// The profile document (a file, or `-` for standard input): `{"kind": "semantic" |
        /// "complexity" | "adaptive" | "quality", "config": {...}, "default_target": "...",
        /// "tags": [...]}`.
        from: String,
    },
}

pub async fn run(ctx: &Ctx, command: AutorouteCommand) -> Result<(), CliError> {
    let AutorouteCommand::Configure { name, from } = command;
    let document = read_json_source(&from)?;
    let client = ctx.admin_client().await?;
    let object = document
        .as_object()
        .ok_or_else(|| CliError::usage("the profile document must be a JSON object"))?;
    let kind = object
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| CliError::usage("the profile document needs a `kind`"))?;
    let config = object.get("config").cloned().unwrap_or_else(|| json!({}));

    // The gateway lists every rule the profile breaks and writes nothing.
    let mut check = Map::new();
    check.insert("kind".into(), json!(kind));
    check.insert("config".into(), config.clone());
    if let Some(target) = object.get("default_target") {
        check.insert("default_target".into(), target.clone());
    }
    let (verdict, _) = client
        .admin()
        .send(
            Method::POST,
            VALIDATE,
            Some(&Value::Object(check)),
            &WriteOptions::default(),
        )
        .await?;
    if verdict.get("valid").and_then(Value::as_bool) == Some(false) {
        ctx.print(&verdict)?;
        return Err(CliError::usage("the router profile is not valid"));
    }

    let admin = client.admin();
    let existing: Vec<Value> = admin.list(PROFILES, &[]).try_collect().await?;
    let found = existing
        .iter()
        .find(|p| p.get("name").and_then(Value::as_str) == Some(name.as_str()))
        .and_then(|p| p.get("id").and_then(Value::as_str).map(str::to_owned));
    let reply = match found {
        Some(id) => {
            let path = encode_path(&["admin", "v1", "router-profiles", &id]);
            let version = super::read_version(&client, &path).await?;
            let mut patch = Map::new();
            patch.insert("config".into(), config);
            for field in ["default_target", "tags"] {
                if let Some(value) = object.get(field) {
                    patch.insert(field.into(), value.clone());
                }
            }
            let opts = WriteOptions {
                if_match: Some(version),
                idempotency_key: None,
            };
            admin
                .send(Method::PATCH, &path, Some(&Value::Object(patch)), &opts)
                .await?
                .0
        }
        None => {
            let mut body = Map::new();
            body.insert("name".into(), json!(name));
            body.insert("kind".into(), json!(kind));
            body.insert("config".into(), config);
            for field in ["org_id", "default_target", "tags"] {
                if let Some(value) = object.get(field) {
                    body.insert(field.into(), value.clone());
                }
            }
            admin
                .send(
                    Method::POST,
                    PROFILES,
                    Some(&Value::Object(body)),
                    &write_opts_with_key(),
                )
                .await?
                .0
        }
    };
    ctx.print(&reply)?;
    eprintln!("Use it with `litellm up --model {name}`.");
    Ok(())
}
