use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::Subcommand;
use futures_util::TryStreamExt as _;
use http::Method;
use litellm_client::{Client, WriteOptions, encode_path};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Ctx, read_json_source, read_text_source, read_version, write_opts_with_key};
use crate::exit::CliError;

const DEPLOYMENTS: &str = "/admin/v1/deployments";
const GROUPS: &str = "/admin/v1/model-groups";
const CREDENTIALS: &str = "/admin/v1/credentials";

#[derive(Debug, Subcommand)]
pub enum ModelsCommand {
    List,
    Get {
        id: String,
    },
    /// Create a deployment from a JSON document (a file, or `-` for standard input).
    Add {
        from: String,
    },
    /// Change a deployment from a JSON document; sends the version you read as If-Match.
    Update {
        id: String,
        from: String,
    },
    Delete {
        id: String,
    },
    /// Load model groups, credentials and deployments from a seed file.
    Import {
        seed: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
pub enum ModelGroupsCommand {
    List,
}

pub async fn run_models(ctx: &Ctx, command: ModelsCommand) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    match command {
        ModelsCommand::List => list(ctx, &client, DEPLOYMENTS).await,
        ModelsCommand::Get { id } => {
            let (item, _) = client.admin().get(&item_path(DEPLOYMENTS, &id)).await?;
            ctx.print(&item)
        }
        ModelsCommand::Add { from } => {
            let body = read_json_source(&from)?;
            let (created, _) = client
                .admin()
                .send(
                    Method::POST,
                    DEPLOYMENTS,
                    Some(&body),
                    &write_opts_with_key(),
                )
                .await?;
            ctx.print(&created)
        }
        ModelsCommand::Update { id, from } => {
            let body = read_json_source(&from)?;
            let path = item_path(DEPLOYMENTS, &id);
            let version = read_version(&client, &path).await?;
            let opts = WriteOptions {
                if_match: Some(version),
                idempotency_key: None,
            };
            let (reply, _) = client
                .admin()
                .send(Method::PATCH, &path, Some(&body), &opts)
                .await?;
            ctx.print(&reply)
        }
        ModelsCommand::Delete { id } => {
            let path = item_path(DEPLOYMENTS, &id);
            let version = read_version(&client, &path).await?;
            let opts = WriteOptions {
                if_match: Some(version),
                idempotency_key: None,
            };
            client
                .admin()
                .send(Method::DELETE, &path, None, &opts)
                .await?;
            Ok(())
        }
        ModelsCommand::Import { seed } => import(ctx, &client, &seed).await,
    }
}

pub async fn run_groups(ctx: &Ctx, command: ModelGroupsCommand) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    match command {
        ModelGroupsCommand::List => list(ctx, &client, GROUPS).await,
    }
}

fn item_path(collection: &str, id: &str) -> String {
    let name = collection.rsplit('/').next().unwrap_or_default();
    encode_path(&["admin", "v1", name, id])
}

async fn list(ctx: &Ctx, client: &Client, path: &str) -> Result<(), CliError> {
    let admin = client.admin();
    let items: Vec<Value> = admin.list(path, &[]).try_collect().await?;
    ctx.print(&Value::Array(items))
}

/// The seed file of the server (design 8.12): `[[credentials]]`, `[[model_groups]]` and
/// `[[deployments]]`. The CLI cannot depend on the server's types, so it reads the same keys with
/// its own, and refuses any other key exactly like the server.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seed {
    #[serde(default)]
    pub credentials: Vec<SeedCredential>,
    #[serde(default)]
    pub model_groups: Vec<SeedGroup>,
    #[serde(default)]
    pub deployments: Vec<SeedDeployment>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedCredential {
    pub name: String,
    pub kind: String,
    pub payload: toml::Value,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedGroup {
    pub name: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedDeployment {
    pub model_group: String,
    pub provider: String,
    pub endpoint: toml::Value,
    pub upstream_model: String,
    #[serde(default)]
    pub credential: Option<String>,
    #[serde(default = "enabled")]
    pub enabled: bool,
}

fn enabled() -> bool {
    true
}

impl std::fmt::Debug for SeedCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SeedCredential")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// Parses a seed. The error carries the line, never the text of the file.
pub fn parse_seed(text: &str) -> Result<Seed, CliError> {
    toml::from_str(text).map_err(|error| {
        let line = error
            .span()
            .and_then(|span| text.get(..span.start))
            .map_or(0, |head| head.matches('\n').count())
            + 1;
        CliError::usage(format!(
            "invalid seed file (line {line}): {}",
            error.message()
        ))
    })
}

fn id_of(created: &Value) -> Result<String, CliError> {
    created
        .get("id")
        .or_else(|| created.get("key_id"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| CliError::other("the gateway answered a create without an id"))
}

async fn create(client: &Client, path: &str, body: &Value) -> Result<Value, CliError> {
    let (created, _) = client
        .admin()
        .send(Method::POST, path, Some(body), &write_opts_with_key())
        .await?;
    Ok(created)
}

async fn import(ctx: &Ctx, client: &Client, file: &std::path::Path) -> Result<(), CliError> {
    let seed = parse_seed(&read_text_source(&file.display().to_string())?)?;
    let mut credential_ids: BTreeMap<String, String> = BTreeMap::new();
    for credential in &seed.credentials {
        let payload = serde_json::to_value(&credential.payload)
            .map_err(|_| CliError::usage("a credential payload is not representable as JSON"))?;
        let body = json!({"name": credential.name, "kind": credential.kind, "payload": payload});
        let created = create(client, CREDENTIALS, &body).await?;
        credential_ids.insert(credential.name.clone(), id_of(&created)?);
    }
    let mut group_ids: BTreeMap<String, String> = BTreeMap::new();
    for group in &seed.model_groups {
        let created = create(client, GROUPS, &json!({"name": group.name})).await?;
        group_ids.insert(group.name.clone(), id_of(&created)?);
    }
    for deployment in &seed.deployments {
        let group_id = group_ids.get(&deployment.model_group).ok_or_else(|| {
            CliError::usage(format!(
                "a deployment names the unknown model group `{}`",
                deployment.model_group
            ))
        })?;
        let endpoint = serde_json::to_value(&deployment.endpoint)
            .map_err(|_| CliError::usage("a deployment endpoint is not representable as JSON"))?;
        let mut body = json!({
            "group_id": group_id,
            "provider": deployment.provider,
            "endpoint": endpoint,
            "upstream_model": deployment.upstream_model,
        });
        if let Some(name) = &deployment.credential {
            let id = credential_ids.get(name).ok_or_else(|| {
                CliError::usage(format!(
                    "a deployment names the unknown credential `{name}`"
                ))
            })?;
            body["credential_id"] = json!(id);
        }
        let created = create(client, DEPLOYMENTS, &body).await?;
        if !deployment.enabled {
            let id = id_of(&created)?;
            let path = encode_path(&["admin", "v1", "deployments", &id, "disable"]);
            client
                .admin()
                .send(
                    Method::POST,
                    &path,
                    Some(&json!({})),
                    &WriteOptions::default(),
                )
                .await?;
        }
    }
    ctx.print(&json!({
        "credentials": seed.credentials.len(),
        "model_groups": seed.model_groups.len(),
        "deployments": seed.deployments.len(),
    }))
}
