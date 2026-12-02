use clap::Subcommand;
use futures_util::TryStreamExt as _;
use http::Method;
use litellm_client::{Client, WriteOptions, encode_path};
use serde_json::Value;

use super::{Ctx, read_json_source, read_text_source, read_version, write_opts_with_key};
use crate::exit::CliError;

#[derive(Debug, Subcommand)]
pub enum ResourceCommand {
    List,
    Get {
        id: String,
    },
    /// Create from a JSON document (a file, or `-` for standard input).
    Create {
        from: String,
    },
    /// Change from a JSON document; sends the version you read as If-Match.
    Update {
        id: String,
        from: String,
    },
    Delete {
        id: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum CredentialsCommand {
    List,
    Get {
        id: String,
    },
    /// Create a provider credential. The JSON document with the secret payload comes from a
    /// file (`--from-file`) or standard input (`--from-stdin`), never from an argument.
    Create {
        #[arg(long, conflicts_with = "from_stdin")]
        from_file: Option<String>,
        #[arg(long)]
        from_stdin: bool,
    },
    Delete {
        id: String,
    },
}

fn collection(resource: &str) -> String {
    encode_path(&["admin", "v1", resource])
}

fn item(resource: &str, id: &str) -> String {
    encode_path(&["admin", "v1", resource, id])
}

pub async fn run(ctx: &Ctx, resource: &str, command: ResourceCommand) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    match command {
        ResourceCommand::List => list(ctx, &client, resource).await,
        ResourceCommand::Get { id } => get(ctx, &client, resource, &id).await,
        ResourceCommand::Create { from } => create(ctx, &client, resource, &from).await,
        ResourceCommand::Update { id, from } => {
            let body = read_json_source(&from)?;
            let path = item(resource, &id);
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
        ResourceCommand::Delete { id } => delete(&client, resource, &id).await,
    }
}

pub async fn run_credentials(ctx: &Ctx, command: CredentialsCommand) -> Result<(), CliError> {
    let client = ctx.admin_client().await?;
    match command {
        CredentialsCommand::List => list(ctx, &client, "credentials").await,
        CredentialsCommand::Get { id } => get(ctx, &client, "credentials", &id).await,
        CredentialsCommand::Create {
            from_file,
            from_stdin,
        } => {
            let source = match (from_file, from_stdin) {
                (Some(path), false) => path,
                (None, true) => "-".to_owned(),
                _ => {
                    return Err(CliError::usage(
                        "give the credential document with --from-file <path> or --from-stdin",
                    ));
                }
            };
            let text = read_text_source(&source)?;
            let body: Value = serde_json::from_str(&text)
                .map_err(|e| CliError::usage(format!("the input is not valid JSON ({e})")))?;
            let (created, _) = client
                .admin()
                .send(
                    Method::POST,
                    &collection("credentials"),
                    Some(&body),
                    &write_opts_with_key(),
                )
                .await?;
            ctx.print(&created)
        }
        CredentialsCommand::Delete { id } => delete(&client, "credentials", &id).await,
    }
}

async fn list(ctx: &Ctx, client: &Client, resource: &str) -> Result<(), CliError> {
    let path = collection(resource);
    let admin = client.admin();
    let items: Vec<Value> = admin.list(&path, &[]).try_collect().await?;
    ctx.print(&Value::Array(items))
}

async fn get(ctx: &Ctx, client: &Client, resource: &str, id: &str) -> Result<(), CliError> {
    let (found, _) = client.admin().get(&item(resource, id)).await?;
    ctx.print(&found)
}

async fn create(ctx: &Ctx, client: &Client, resource: &str, from: &str) -> Result<(), CliError> {
    let body = read_json_source(from)?;
    let (created, _) = client
        .admin()
        .send(
            Method::POST,
            &collection(resource),
            Some(&body),
            &write_opts_with_key(),
        )
        .await?;
    ctx.print(&created)
}

async fn delete(client: &Client, resource: &str, id: &str) -> Result<(), CliError> {
    let path = item(resource, id);
    let version = read_version(client, &path).await?;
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
