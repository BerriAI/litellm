use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::Subcommand;
use futures_util::TryStreamExt as _;
use http::Method;
use litellm_client::{Client, WriteOptions, encode_path};
use litellm_util::seed::SeedDocument;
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

/// Parses a seed with the server's own parser (`litellm_util::seed`): the same keys, the same
/// refusal of unknown keys. The error carries the line, never the text of the file.
pub fn parse_seed(text: &str) -> Result<SeedDocument, CliError> {
    litellm_util::seed::parse_seed(text)
        .map_err(|error| CliError::usage(format!("invalid seed file: {error}")))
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
        let mut body = serde_json::Map::new();
        body.insert("group_id".to_owned(), json!(group_id));
        body.insert("provider".to_owned(), json!(deployment.provider));
        body.insert("endpoint".to_owned(), endpoint);
        body.insert(
            "upstream_model".to_owned(),
            json!(deployment.upstream_model),
        );
        if let Some(billing) = &deployment.failed_job_billing {
            body.insert("params".to_owned(), json!({"failed_job_billing": billing}));
        }
        if let Some(name) = &deployment.credential {
            let id = credential_ids.get(name).ok_or_else(|| {
                CliError::usage(format!(
                    "a deployment names the unknown credential `{name}`"
                ))
            })?;
            body.insert("credential_id".to_owned(), json!(id));
        }
        let created = create(client, DEPLOYMENTS, &Value::Object(body)).await?;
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
