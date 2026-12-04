//! The inputs of a stdio launch (plan P7 Task 36, design §8.10.13): what the sandbox runner needs
//! to start an instance for one call, resolved from the server, the spec it pins and the caller.

use futures_util::future::BoxFuture;
use litellm_domain::mcp::server::McpServerDef;
use litellm_domain::mcp::variable::VarScope;
use litellm_domain::sandbox::wire::WireEnv;
use litellm_ports::config::McpServerRow;
use litellm_ports::mcp::{
    CallContext, ResolvedCredential, StdioInputError, StdioInputs, StdioLaunch, StdioSpecRepo,
    UserVariableStore,
};
use litellm_ports::sandbox::SpecRef;
use litellm_util::secret::SecretValue;

use super::server_credentials::{ServerSecret, ServerSecrets};
use crate::config::SnapshotHandle;

/// Resolves what the launch of a stdio server needs for one call (design §8.10.13): the spec
/// version the server pins, the instance key part of the spec's isolation, and the environment its
/// whitelist names. A literal is taken as it is, a variable from the server's global variables
/// credential or the caller's own values, a header from the caller's request, and a credential
/// only when it is the server's own. Anything missing fails the call; nothing is replaced by
/// another caller's value.
/// The live row of a server definition: its id, variables and credential.
pub trait ServerRows: Send + Sync {
    fn row(&self, server: &McpServerDef) -> Option<McpServerRow>;
}

/// The rows of the configuration snapshot, found by owner and name.
impl ServerRows for SnapshotHandle {
    fn row(&self, server: &McpServerDef) -> Option<McpServerRow> {
        let snapshot = self.load();
        let scope = match server.owner_org {
            Some(org) => snapshot.orgs.get(&org).map(|config| &config.mcp),
            None => Some(&snapshot.global.mcp),
        }?;
        scope
            .servers
            .iter()
            .find(|row| row.def.name == server.name)
            .cloned()
    }
}

pub struct ServerStdioInputs<S, V, Sec, R> {
    specs: S,
    variables: V,
    secrets: Sec,
    servers: R,
}

impl<S, V, Sec, R> ServerStdioInputs<S, V, Sec, R> {
    pub fn new(
        specs: S,
        variables: V,
        secrets: Sec,
        servers: R,
    ) -> ServerStdioInputs<S, V, Sec, R> {
        ServerStdioInputs {
            specs,
            variables,
            secrets,
            servers,
        }
    }
}

fn header_value_ok(value: &str) -> bool {
    !value.contains(['\0', '\r', '\n'])
}

impl<S, V, Sec, R> StdioInputs for ServerStdioInputs<S, V, Sec, R>
where
    S: StdioSpecRepo + 'static,
    V: UserVariableStore + 'static,
    Sec: ServerSecrets + 'static,
    R: ServerRows + 'static,
{
    fn resolve<'a>(
        &'a self,
        server: &'a McpServerDef,
        _cred: &'a ResolvedCredential,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<StdioLaunch, litellm_ports::mcp::StdioInputError>> {
        use StdioInputError as E;
        Box::pin(async move {
            let row = self.servers.row(server).ok_or(E::Missing)?;
            let spec_id = server.stdio_spec.ok_or(E::Missing)?;
            let stored = self
                .specs
                .get(spec_id)
                .await
                .map_err(|error| {
                    tracing::error!(event = "stdio_spec_unavailable", %error);
                    E::Unavailable
                })?
                .ok_or(E::Missing)?;
            let caller = &ctx.caller;
            let isolation_key = match stored.spec.isolation.as_str() {
                "shared" => "shared".to_owned(),
                "per_user" => format!("user:{}", caller.user.ok_or(E::Missing)?),
                "per_session" => {
                    format!("session:{}", caller.session.as_deref().ok_or(E::Missing)?)
                }
                _ => return Err(E::Invalid),
            };
            let org = server.owner_org.or(caller.org).ok_or(E::Missing)?;
            let mut user_values = None;
            let mut global_values = None;
            let mut env = Vec::with_capacity(stored.spec.env.len());
            for item in &stored.spec.env {
                match item {
                    WireEnv::Literal { name, value } => {
                        env.push((name.clone(), SecretValue::new(value.as_str())));
                    }
                    WireEnv::RequestHeader { name, header } => {
                        let value = caller
                            .headers
                            .get(&header.to_ascii_lowercase())
                            .ok_or(E::Missing)?;
                        if !header_value_ok(value.expose()) {
                            return Err(E::Invalid);
                        }
                        env.push((name.clone(), value.clone()));
                    }
                    WireEnv::CredentialRef { name, credential } => {
                        if row.credential_id != Some(*credential) {
                            return Err(E::Invalid);
                        }
                        match self.secrets.open(&row).await.map_err(|error| {
                            tracing::error!(event = "stdio_credential_unavailable", %error);
                            E::Unavailable
                        })? {
                            ServerSecret::Value(secret) => env.push((name.clone(), secret)),
                            _ => return Err(E::Invalid),
                        }
                    }
                    WireEnv::Variable { name, variable } => {
                        let declared = row
                            .variables
                            .iter()
                            .find(|candidate| candidate.name == *variable)
                            .ok_or(E::Invalid)?;
                        let value = match declared.scope {
                            VarScope::Global => {
                                if global_values.is_none() {
                                    let stored = self.secrets.global_values(&row).await;
                                    global_values = Some(stored.map_err(|error| {
                                        tracing::error!(
                                            event = "stdio_variable_unavailable",
                                            %error
                                        );
                                        E::Unavailable
                                    })?);
                                }
                                global_values
                                    .as_ref()
                                    .and_then(|values| values.get(variable))
                                    .cloned()
                                    .ok_or(E::Missing)?
                            }
                            VarScope::User => {
                                if user_values.is_none() {
                                    let user = caller.user.ok_or(E::Missing)?;
                                    let stored = self
                                        .variables
                                        .get(user, row.id)
                                        .await
                                        .map_err(|error| {
                                            tracing::error!(event = "stdio_variables_unavailable", %error);
                                            E::Unavailable
                                        })?
                                        .ok_or(E::Missing)?;
                                    user_values = Some(stored.values);
                                }
                                user_values
                                    .as_ref()
                                    .and_then(|values| values.get(variable))
                                    .cloned()
                                    .ok_or(E::Missing)?
                            }
                        };
                        env.push((name.clone(), value));
                    }
                }
            }
            Ok(StdioLaunch {
                server: row.id,
                spec: SpecRef {
                    spec_id,
                    version: stored.version,
                },
                org,
                isolation_key,
                env,
            })
        })
    }
}
