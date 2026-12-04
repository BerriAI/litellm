use std::path::PathBuf;

use clap::Subcommand;
use futures_util::TryStreamExt as _;
use http::Method;
use litellm_client::{Client, ClientError, IdempotencyKey, WriteOptions, encode_path};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::{Ctx, read_text_source, read_version, write_opts_with_key};
use crate::exit::{CliError, CliExit};

const KEYS: &str = "/admin/v1/keys";
const DEFAULT_SCOPES: [&str; 1] = ["inference"];

#[derive(Debug, Subcommand)]
pub enum KeysCommand {
    /// List the keys you can see.
    List {
        #[arg(long)]
        team_id: Option<String>,
        /// Only your own keys.
        #[arg(long)]
        mine: bool,
    },
    Get {
        id: String,
    },
    /// Create a key. The plaintext is printed once, here.
    Create {
        #[arg(long)]
        name: String,
        #[arg(long)]
        team_id: Option<String>,
        /// Scopes of the key (default: inference).
        #[arg(long = "scope")]
        scopes: Vec<String>,
        #[arg(long = "allowed-model")]
        allowed_models: Vec<String>,
    },
    /// Change a key; sends the version you read as If-Match.
    Update {
        id: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long = "allowed-model")]
        allowed_models: Option<Vec<String>>,
    },
    /// Issue a new secret for a key. The plaintext is printed once, here.
    Rotate {
        id: String,
    },
    Revoke {
        id: String,
    },
    Block {
        id: String,
    },
    Unblock {
        id: String,
    },
    /// Create keys from a CSV or JSON file; rerunning the same file creates nothing twice.
    Import {
        file: PathBuf,
    },
}

pub async fn run(ctx: &Ctx, command: KeysCommand) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    match command {
        KeysCommand::List { team_id, mine } => {
            let mut query: Vec<(&str, &str)> = Vec::new();
            if let Some(team) = team_id.as_deref() {
                query.push(("team_id", team));
            }
            if mine {
                query.push(("owner", "me"));
            }
            let admin = client.admin();
            let items: Vec<Value> = admin.list(KEYS, &query).try_collect().await?;
            ctx.print(&Value::Array(items))
        }
        KeysCommand::Get { id } => {
            let (key, _) = client.admin().get(&key_path(&id, None)).await?;
            ctx.print(&key)
        }
        KeysCommand::Create {
            name,
            team_id,
            scopes,
            allowed_models,
        } => {
            let team = resolve_team(ctx, &client, team_id).await?;
            let body = create_body(&team, &name, &scopes, &allowed_models);
            let (issued, _) = client
                .admin()
                .send(Method::POST, KEYS, Some(&body), &write_opts_with_key())
                .await?;
            ctx.print(&issued)
        }
        KeysCommand::Update {
            id,
            name,
            allowed_models,
        } => {
            let path = key_path(&id, None);
            let version = read_version(&client, &path).await?;
            let mut body = Map::new();
            if let Some(name) = name {
                body.insert("name".into(), json!(name));
            }
            if let Some(models) = allowed_models {
                body.insert("allowed_models".into(), json!(models));
            }
            let opts = WriteOptions {
                if_match: Some(version),
                idempotency_key: None,
            };
            let (reply, _) = client
                .admin()
                .send(Method::PATCH, &path, Some(&Value::Object(body)), &opts)
                .await?;
            ctx.print(&reply)
        }
        KeysCommand::Rotate { id } => {
            let (issued, _) = client
                .admin()
                .send(
                    Method::POST,
                    &key_path(&id, Some("rotate")),
                    Some(&json!({})),
                    &write_opts_with_key(),
                )
                .await?;
            ctx.print(&issued)
        }
        KeysCommand::Revoke { id } => action(ctx, &client, &id, "revoke").await,
        KeysCommand::Block { id } => action(ctx, &client, &id, "block").await,
        KeysCommand::Unblock { id } => action(ctx, &client, &id, "unblock").await,
        KeysCommand::Import { file } => import(ctx, &client, &file).await,
    }
}

fn key_path(id: &str, action: Option<&str>) -> String {
    match action {
        Some(action) => encode_path(&["admin", "v1", "keys", id, action]),
        None => encode_path(&["admin", "v1", "keys", id]),
    }
}

async fn action(ctx: &Ctx, client: &Client, id: &str, name: &str) -> Result<(), CliError> {
    let (reply, _) = client
        .admin()
        .send(
            Method::POST,
            &key_path(id, Some(name)),
            Some(&json!({})),
            &WriteOptions::default(),
        )
        .await?;
    ctx.print(&reply)
}

/// The team a new key belongs to: the one named, else the profile's, else the only team of the
/// caller.
pub async fn resolve_team(
    ctx: &Ctx,
    client: &Client,
    explicit: Option<String>,
) -> Result<String, CliError> {
    if let Some(team) = explicit.or_else(|| ctx.profile.team_id.clone()) {
        return Ok(team);
    }
    let (me, _) = client.admin().get("/admin/v1/me").await?;
    let teams: Vec<&str> = me
        .get("teams")
        .and_then(Value::as_array)
        .map(|t| t.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    match teams.as_slice() {
        [only] => Ok((*only).to_owned()),
        [] => Err(CliError::usage("you belong to no team; pass --team-id")),
        _ => Err(CliError::usage(
            "you belong to several teams; pass --team-id or `litellm config set team_id <id>`",
        )),
    }
}

pub fn create_body(team: &str, name: &str, scopes: &[String], models: &[String]) -> Value {
    let scopes: Vec<String> = if scopes.is_empty() {
        DEFAULT_SCOPES.iter().map(|s| (*s).to_owned()).collect()
    } else {
        scopes.to_vec()
    };
    json!({"team_id": team, "name": name, "scopes": scopes, "allowed_models": models})
}

/// The rows of an import file: a JSON array of objects, or CSV with a header line (`scopes` and
/// `allowed_models` cells are `;` separated).
pub fn parse_rows(file: &std::path::Path, text: &str) -> Result<Vec<Map<String, Value>>, CliError> {
    let is_json = file
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| CliError::usage(format!("the import file is not valid JSON ({e})")))?;
        let rows = value
            .as_array()
            .ok_or_else(|| CliError::usage("the import file must hold a JSON array"))?;
        return rows
            .iter()
            .map(|row| {
                row.as_object()
                    .cloned()
                    .ok_or_else(|| CliError::usage("every row must be a JSON object"))
            })
            .collect();
    }
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines
        .next()
        .ok_or_else(|| CliError::usage("the import file is empty"))?
        .split(',')
        .map(str::trim)
        .collect();
    Ok(lines
        .map(|line| {
            let mut row = Map::new();
            for (column, cell) in header.iter().zip(line.split(',')) {
                let cell = cell.trim();
                let value = if matches!(*column, "scopes" | "allowed_models") {
                    json!(
                        cell.split(';')
                            .filter(|s| !s.is_empty())
                            .collect::<Vec<_>>()
                    )
                } else {
                    json!(cell)
                };
                row.insert((*column).to_owned(), value);
            }
            row
        })
        .collect())
}

/// The idempotency key of one import row: stable for the same file content and row number, so a
/// rerun is the same write.
pub fn row_key(file_text: &str, row: usize) -> IdempotencyKey {
    let digest = Sha256::digest(format!("{}:{row}", hex::encode(Sha256::digest(file_text))));
    IdempotencyKey::from_text(hex::encode(digest))
}

async fn import(ctx: &Ctx, client: &Client, file: &std::path::Path) -> Result<(), CliError> {
    let text = read_text_source(&file.display().to_string())?;
    let rows = parse_rows(file, &text)?;
    let mut failures = 0usize;
    let mut report = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let number = index + 1;
        let outcome = import_row(ctx, client, row, &text, number).await;
        let line = match &outcome {
            Ok(id) if id.is_empty() => json!({"row": number, "status": "already_created"}),
            Ok(id) => json!({"row": number, "status": "created", "key_id": id}),
            Err(error) => {
                failures += 1;
                json!({"row": number, "status": "failed", "error": error.to_string()})
            }
        };
        report.push(line);
    }
    // Only ids and statuses are reported: a secret never goes into the progress output.
    ctx.print(&Value::Array(report))?;
    if failures > 0 {
        return Err(CliError::new(
            CliExit::Other,
            format!("{failures} of {} rows failed", rows.len()),
        ));
    }
    Ok(())
}

async fn import_row(
    ctx: &Ctx,
    client: &Client,
    row: &Map<String, Value>,
    text: &str,
    number: usize,
) -> Result<String, ClientError> {
    let field = |name: &str| row.get(name).and_then(Value::as_str).map(str::to_owned);
    let list = |name: &str| -> Vec<String> {
        row.get(name)
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    let name = field("name").ok_or_else(|| ClientError::Decode {
        path: format!("row {number}.name"),
    })?;
    let team = field("team_id")
        .or_else(|| ctx.profile.team_id.clone())
        .ok_or_else(|| ClientError::Decode {
            path: format!("row {number}.team_id"),
        })?;
    let body = create_body(&team, &name, &list("scopes"), &list("allowed_models"));
    let opts = WriteOptions {
        if_match: None,
        idempotency_key: Some(row_key(text, number)),
    };
    let sent = client
        .admin()
        .send(Method::POST, KEYS, Some(&body), &opts)
        .await;
    // A rerun of the same row answers 409 secret_already_issued: the key exists, nothing to do.
    let issued = match sent {
        Ok((issued, _)) => issued,
        Err(ClientError::Api(api)) if api.code == "secret_already_issued" => {
            return Ok(String::new());
        }
        Err(other) => return Err(other),
    };
    Ok(issued
        .get("key_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned())
}
