use clap::Args;
use http::Method;
use litellm_client::WriteOptions;
use serde_json::Value;

use super::{Ctx, read_json_source};
use crate::exit::CliError;

#[derive(Debug, Args)]
pub struct HttpArgs {
    /// GET, POST, PUT, PATCH or DELETE.
    pub method: String,
    /// A path under /admin/v1/ or /auth/v1/.
    pub path: String,
    /// The JSON body: inline, `@file`, or `-` for standard input.
    #[arg(long)]
    pub data: Option<String>,
}

fn body_of(data: &str) -> Result<Value, CliError> {
    match data.strip_prefix('@') {
        Some(file) => read_json_source(file),
        None if data == "-" => read_json_source("-"),
        None => serde_json::from_str(data)
            .map_err(|e| CliError::usage(format!("--data is not valid JSON ({e})"))),
    }
}

/// A raw management call. The client refuses paths outside the management prefixes, so the
/// login token cannot be sent to the data plane or to another host, and it does not follow
/// redirects to another origin.
pub async fn run(ctx: &Ctx, args: HttpArgs) -> Result<(), CliError> {
    let method = Method::from_bytes(args.method.to_ascii_uppercase().as_bytes())
        .map_err(|_| CliError::usage("the method is not valid"))?;
    let body = args.data.as_deref().map(body_of).transpose()?;
    let client = ctx.admin_client().await?;
    let (answer, _) = client
        .admin()
        .send(method, &args.path, body.as_ref(), &WriteOptions::default())
        .await?;
    ctx.print(&answer)
}
