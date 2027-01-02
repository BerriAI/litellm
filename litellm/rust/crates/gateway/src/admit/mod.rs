//! Which requests the gateway answers itself. In front of the Python proxy every other request
//! goes to Python, and standalone answers it 501.
//!
//! [`Admit`] holds what the Rust app was built from, and each request is put to the three stages
//! of checks in `checks`. This is the only part that does IO: it authenticates the caller before
//! the `CALLER` stage, reads the body with `body` before the `BODY` stage, or before it
//! authenticates when the caller presents a JWT, and reads the end user the body names once every
//! check has passed. A body that names a model id listed for Claude Code is read as naming the route
//! the id stands for, so authentication, every check and the Rust call see that route.

mod body;
mod checks;
mod claude_code;
mod python_enforced;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{body::Body, extract::Request, http::request::Parts};
use litellm_callbacks_prometheus::services::Services;
use litellm_config::{Config, Environment};
use litellm_core_utils::get_llm_provider_logic::LlmProviders;
use litellm_gateway_auth::{Auth, Authenticated, Error as AuthError, Preauthenticated};
use litellm_gateway_auth_core::{
    Allowlists, AuthzDenial, Caller, Credential, Model, authz::ModelList,
};
use litellm_gateway_inference::{JsonObject, MAX_BODY_BYTES, routing};
use litellm_repositories::SpendLogRepository;
use litellm_router_core::{Router, registry::DeploymentFilter};
use serde_json::Value;

use crate::{
    AppState, Gateway, McpServers, StoredConfig,
    callbacks::{budgets, parallel_request_limiter, registration},
    host::{self, RustHost, RustRows, auth::AuthStore},
    middleware::{ModelRefused, body_limit, request_allowlist, root_path},
};
use checks::Fields;
pub use checks::Reason;
pub use python_enforced::{
    Companion, Enforcement, PythonEnforced, Settings as PythonEnforcedSettings,
};

const FLEET_BUDGET_LOOKUP_DEADLINE: Duration = Duration::from_secs(10);

/// Why the gateway does not serve a request the way the Python proxy would.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error, strum::IntoStaticStr)]
pub enum Refused {
    #[error("the gateway is not running the proxy's configuration")]
    #[strum(serialize = "configuration")]
    Configuration,
    #[error("the proxy's configuration has a setting the gateway does not honor yet")]
    #[strum(serialize = "settings")]
    Settings,
    #[error("the gateway does not serve this route")]
    #[strum(serialize = "route")]
    Route,
    #[error("the gateway cannot check this caller's credential")]
    #[strum(serialize = "credential")]
    Credential,
    #[error("the request carries a header only the proxy reads")]
    #[strum(serialize = "headers")]
    Headers,
    #[error("the request body carries something only the proxy reads")]
    #[strum(serialize = "body")]
    Body,
    #[error("the gateway does not serve this model the way the proxy does")]
    #[strum(serialize = "model")]
    Model,
    #[error("the gateway has not loaded the config the proxy stores in its database yet")]
    #[strum(serialize = "db_config_not_loaded")]
    DbConfigNotLoaded,
}

/// One deployment the router holds: its model group and its provider, or the provider's name when
/// `LlmProviders` does not list it.
type Deployed = (String, Result<LlmProviders, String>);

/// Admits the requests the gateway serves the way the Python proxy would, and refuses every other
/// one, giving it back as the client sent it, with why.
///
/// It is only right about the Rust app built from the same config, so a new config needs both
/// built again and replaced together.
pub struct Admit {
    unserved_exclusion: Option<&'static str>,
    config: Config,
    /// The variables only the environment holds, with the config's `environment_variables` in
    /// front of the process's.
    environment: Environment,
    /// Whether `config` holds the config the proxy stores in its database.
    stored: StoredConfig,
    /// Each deployment the router built from `config`, since only the router knows which provider
    /// serves each one.
    deployed: Vec<Deployed>,
    /// The router the Rust app serves through, which says where a request for a name can be
    /// served and what a call served there asks of its host.
    router: Router,
    /// The Rust host, which says which of a model group's host steps it answers.
    host: RustHost,
    /// The proxy's address and route allowlists, read by the rule the Python proxy reads them with.
    allowlists: Allowlists,
    auth: Auth<RustRows>,
    end_users: EndUsers,
    spend_logs: Option<SpendLogRepository>,
    /// How much of a body is read before its caller is authenticated: the proxy's
    /// `max_request_size_mb` when it applies, and never more than the Rust route reads.
    unauthenticated_body_limit: usize,
    /// The Rust app's inference, which tells whether a caller may call the model it asks for.
    /// `None` leaves every caller with a model list to Python.
    inference: Option<Arc<Gateway>>,
    /// Whether a stored MCP server forwards a caller's header upstream.
    mcp_servers: McpServers,
    /// Whether the Python proxy runs beside the gateway, enforcing what only it enforces.
    companion: Companion,
    /// Where `prometheus_system` records how long authenticating each admitted caller took.
    services: Option<Arc<Services>>,
    /// The spend settings the running spend log writer carries out, the defaults without one.
    spend: litellm_config::SpendSettings,
}

/// Where the end user a body names and the customer app definition are read from.
enum EndUsers {
    /// The store a virtual key is read from.
    Store(Arc<AuthStore>),
    /// The proxy reads no database either, so no end user has a row.
    NoDatabase,
    /// The proxy reads a database the gateway does not, so only the proxy knows what an end
    /// user's row holds.
    Unread,
}

/// The `LiteLLM_Config` row the proxy defines customer apps in.
const CUSTOMER_APPS: &str = "customer_app_definition";

enum EndUserError {
    Forward(Reason),
    Reject(AuthError),
}

fn rejected(mut parts: Parts, body: Body, error: AuthError) -> Request {
    parts
        .extensions
        .insert(Preauthenticated::<RustRows>(Err(error)));
    Request::from_parts(parts, body)
}

fn refuse(request: Parts, body: Body, reason: Reason) -> (Box<Request>, Reason) {
    tracing::debug!(why = %reason.why, over = %reason.over, "admit refused a request over this");
    (Box::new(Request::from_parts(request, body)), reason)
}

/// A key that counts tokens reserves what the body asks for before the call, and only Python's
/// estimator reads a body that carries media, so that call goes to Python.
fn token_estimate(
    caller: &Authenticated<RustRows>,
    path: &str,
    fields: &mut Fields,
) -> Option<Reason> {
    let counts_tokens = parallel_request_limiter::Caller::of(caller).counts_tokens();
    (counts_tokens && parallel_request_limiter::python_estimates(fields, path))
        .then(|| Reason::new(Refused::Body, "media_under_a_token_limit"))
}

/// The model `fields` names, as the auth core is told it. Python hands its auth the answer of
/// `get_model_from_request`, which splits `model` on commas, strips each name and reads
/// `target_model_names` when `model` names nothing. So only a `model` that is one plain name is
/// named here, and any other body is left unread, which declines a decision that needs it.
fn model_from_body(fields: &Fields) -> Model<'_> {
    match fields.get("model").and_then(Value::as_str) {
        Some(model) if !model.is_empty() && model.trim() == model && !model.contains(',') => {
            Model::Named(Some(model))
        }
        _ => Model::Unread,
    }
}

impl Admit {
    /// By the `config` the Rust app `state` is built from, with its environment under it as
    /// `load_config` leaves it, whether `config` holds the config the proxy stores in its
    /// database, and whether the Python proxy runs beside the gateway.
    pub fn new(
        config: &Config,
        state: &AppState,
        stored: StoredConfig,
        companion: Companion,
    ) -> Self {
        let deployments = state
            .inference
            .router
            .registry()
            .deployments(&DeploymentFilter::default());
        let deployed = deployments
            .iter()
            .map(|deployment| {
                let provider = deployment.provider();
                (
                    deployment.model_name.clone(),
                    provider
                        .parse::<LlmProviders>()
                        .map_err(|_| provider.to_owned()),
                )
            })
            .collect();
        Self {
            unserved_exclusion: state.metrics.unserved_exclusion(&config.litellm_settings),
            environment: state.variables.clone(),
            stored,
            auth: state.auth(config),
            spend_logs: state
                .spend_logs
                .as_ref()
                .map(|logs| logs.repository.clone()),
            end_users: match (&state.auth_store, state.database_unread) {
                (Some(store), _) => EndUsers::Store(store.clone()),
                (None, false) => EndUsers::NoDatabase,
                (None, true) => EndUsers::Unread,
            },
            unauthenticated_body_limit: body_limit::max_bytes(
                &config.general_settings,
                &state.entitlements,
            )
            .map_or(MAX_BODY_BYTES, |limit| {
                usize::try_from(limit).map_or(MAX_BODY_BYTES, |limit| limit.min(MAX_BODY_BYTES))
            }),
            host: state.inference.host().clone(),
            inference: Some(state.inference.clone()),
            mcp_servers: state.mcp_servers.clone(),
            companion,
            services: state.services.clone(),
            spend: state
                .spend_logs
                .as_ref()
                .map(|logs| logs.settings())
                .unwrap_or_default(),
            ..Self::with_defaults(config, state.inference.router.clone(), deployed)
        }
    }

    fn verified_reads(&self) -> bool {
        self.companion == Companion::Python
            && matches!(self.end_users, EndUsers::Store(_))
            && self
                .config
                .general_settings
                .allow_requests_on_db_unavailable
    }

    pub const fn companion(&self) -> Companion {
        self.companion
    }

    #[cfg(test)]
    pub(crate) fn over(config: &Config, deployed: Vec<Deployed>) -> Self {
        Self::with_defaults(config, crate::boot::router_without_host(config), deployed)
    }

    fn with_defaults(config: &Config, router: Router, deployed: Vec<Deployed>) -> Self {
        Self {
            router,
            unserved_exclusion: None,
            allowlists: Allowlists::new(&config.general_settings),
            auth: host::auth::auth(config, None, false),
            end_users: EndUsers::NoDatabase,
            spend_logs: None,
            unauthenticated_body_limit: MAX_BODY_BYTES,
            config: config.clone(),
            environment: Environment::default(),
            stored: StoredConfig::Unused,
            deployed,
            host: RustHost::default(),
            inference: None,
            mcp_servers: McpServers::default(),
            companion: Companion::Alone,
            services: None,
            spend: litellm_config::SpendSettings::default(),
        }
    }

    /// Whether `request` is a scrape of the `/metrics` the Rust app mounts when the config
    /// registers the Prometheus logger, matched on the path without its root path, as the app
    /// routes it.
    fn is_scrape(&self, request: &Parts) -> bool {
        request.method == axum::http::Method::GET
            && registration::PROMETHEUS.count_served_spellings(&self.config) > 0
            && matches!(
                root_path::Settings::from_environment(&self.environment).route(request.uri.path()),
                "/metrics" | "/metrics/"
            )
    }

    /// A caller whose model lists do not reach the model it asks for goes to Python, which
    /// answers the refusal itself. The Rust route asks the same question of the same router,
    /// and the auth core answers both. The refusal names the list that refused when the router
    /// judged it.
    fn model_access(
        &self,
        caller: &Authenticated<RustRows>,
        fields: &Fields,
    ) -> Result<(), Option<AuthzDenial>> {
        let Some(model) = fields.get("model").and_then(Value::as_str) else {
            return Ok(());
        };
        match &self.inference {
            Some(inference) => routing::model_denial(inference, caller, model)
                .map_or(Ok(()), |denial| Err(Some(denial))),
            None if host::auth::layers(caller).all(|layer| layer.list() == ModelList::Every) => {
                Ok(())
            }
            None => Err(None),
        }
    }

    /// A key whose model list names a model access group goes to Python, which checks the
    /// budget the proxy's database may hold for that group (`_model_access_group_max_budget_check`).
    /// The gateway reads no group budget, so every group the router knows is taken as budgeted,
    /// even one that does not serve the model asked for.
    fn access_group_budget(&self, caller: &Authenticated<RustRows>) -> Option<Reason> {
        let groups = self.router.registry().access_groups();
        host::auth::allowed_models(caller)
            .iter()
            .any(|name| groups.contains_key(name))
            .then(|| Reason::new(Refused::Credential, "model_access_group_budget"))
    }

    /// A caller with a budget is charged what the Rust route prices its call at, so a call the
    /// route leaves unpriced would charge it nothing and never bring it nearer its budget. Such a
    /// call goes to Python, which prices it: a body asking for what the route leaves unpriced, or a
    /// model group the call can be served by, its fallbacks' too, with a deployment the route does
    /// not price the body at, such as one whose row has no search price for a body offering web
    /// search. One unpriced deployment anywhere in the group or its fallbacks sends the whole
    /// call to Python on purpose, since that is the safe direction for budgets. A deployment that
    /// names a `base_model` sends every caller's call there when the route does not price it, since
    /// Python prices such a call from rows the route does not find and writes its spend log row.
    /// Beside Python, a body offering web search needs a price whoever calls, so a caller with no
    /// budget also gets a spend log row for a search the route cannot price.
    fn unpriced_reason(&self, caller: &Authenticated<RustRows>, fields: &Fields) -> Option<Reason> {
        let supervised_search =
            self.companion == Companion::Python && litellm_inference_messages::searches(fields);
        let needs_price = supervised_search
            || !budgets::counters(caller, budgets::Settings::default()).is_empty();
        if needs_price && let Some(unpriced) = litellm_inference_messages::detect_unpriced(fields) {
            let over = format!("unpriced {}", <&str>::from(unpriced));
            return Some(Reason::new(Refused::Body, over));
        }
        let model = fields.get("model")?.as_str()?;
        let inference = self.inference.as_ref()?;
        let team_id = caller.affiliation.holder.team().map(|team| team.id());
        self.router
            .reach_for_team(model, team_id)?
            .iter()
            .flat_map(|reached| {
                self.router.registry().deployments(&DeploymentFilter {
                    model_name: Some(&reached.group),
                    ..DeploymentFilter::default()
                })
            })
            .filter(|deployment| {
                needs_price || litellm_gateway_inference::base_model(deployment).is_some()
            })
            .find(|deployment| !inference.prices(deployment, fields))
            .map(|deployment| {
                let over = format!(
                    "unpriced model_list.litellm_params.model {}",
                    deployment.params.model
                );
                Reason::new(Refused::Model, over)
            })
    }

    /// Once the proxy's database defines customer apps, Python checks every inference caller
    /// against the app its key, team or project belongs to (`resolve_app_hierarchy`). The gateway
    /// reads no app, so a request goes to Python while the definition names a resource type, or
    /// when it cannot be read.
    async fn customer_apps(&self) -> Option<Reason> {
        let store = match &self.end_users {
            EndUsers::Store(store) => store,
            EndUsers::NoDatabase => return None,
            EndUsers::Unread => return Some(Reason::new(Refused::Settings, CUSTOMER_APPS)),
        };
        match Box::pin(store.app_definition()).await {
            Some(definition) if definition.resource_type.is_none() => None,
            _ => Some(Reason::new(Refused::Settings, CUSTOMER_APPS)),
        }
    }

    async fn with_end_user(
        &self,
        caller: Authenticated<RustRows>,
        fields: &Fields,
    ) -> Result<Authenticated<RustRows>, EndUserError> {
        let Some(end_user_id) = checks::end_user_id(fields) else {
            return Ok(caller);
        };
        let store = match &self.end_users {
            EndUsers::Store(store) => Some(store.as_ref()),
            EndUsers::NoDatabase => None,
            EndUsers::Unread => {
                return Err(EndUserError::Forward(Reason::new(
                    Refused::Body,
                    "end_user",
                )));
            }
        };
        let end_user = match Box::pin(host::auth::find_end_user(store, end_user_id)).await {
            Ok(row) => row,
            Err(litellm_gateway_auth_core::Error::DatabaseFault) if self.verified_reads() => {
                return Err(EndUserError::Reject(AuthError::DatabaseFault));
            }
            Err(_) => {
                return Err(EndUserError::Forward(Reason::new(
                    Refused::Body,
                    "end_user",
                )));
            }
        };
        if let Some(column) = host::auth::unserved_end_user(&end_user) {
            return Err(EndUserError::Forward(Reason::new(Refused::Body, column)));
        }
        Ok(Authenticated::from(Caller {
            end_user: Some(end_user),
            ..Caller::clone(&caller)
        }))
    }

    /// [`body::parsed`], with a Claude Code model id read as the route it stands for.
    async fn fields(&self, parts: &Parts, body: Body, limit: usize) -> (Body, Option<Fields>) {
        let (body, fields) = body::read_json_fields(parts, body, limit).await;
        let Some(mut fields) = fields else {
            return (body, None);
        };
        let route = fields
            .get("model")
            .and_then(Value::as_str)
            .and_then(|model| {
                claude_code::convert_claude_code_name_to_litellm(&self.router.registry(), model)
            });
        if let Some(route) = route {
            fields.insert("model".to_owned(), Value::String(route));
        }
        (body, Some(fields))
    }

    async fn fleet_budget(&self, caller: &Authenticated<RustRows>) -> Option<Reason> {
        let repository = self.spend_logs.as_ref()?;
        if budgets::counters(caller, budgets::Settings::default()).is_empty() {
            return None;
        }
        let configured = tokio::time::timeout(
            FLEET_BUDGET_LOOKUP_DEADLINE,
            repository.replication_configured(),
        )
        .await;
        (!matches!(configured, Ok(Ok(false))))
            .then(|| Reason::new(Refused::Settings, "spend_log_replication"))
    }

    /// The body is read only for a request that passes every other check, and parsed once: an
    /// admitted request carries it parsed, as the [`JsonObject`] the route takes. A refused request
    /// keeps the bytes the client sent and carries nothing more. A JWT is the one caller whose
    /// body is read before it is authenticated, since the core picks its team and judges its role
    /// and scopes by the model the body names. That read stops at the proxy's request size limit,
    /// so a caller nobody has verified cannot make the gateway hold more than Python would take,
    /// and a larger body is sent on unread for the Rust limit or Python to refuse. The checks still run in the same order, so a JWT
    /// the core refuses goes to Python over that refusal whatever its body holds. A request the proxy's allowlists
    /// leave out is admitted as sent, before its caller or body is read, as Python refuses it before
    /// it reads either, and `middleware::request_allowlist` refuses it in the Rust app. A sign-in the
    /// caller's user owes is made last, so a request any check sends to Python has written nothing here.
    /// A scrape of `/metrics` is put to the `SCRAPE` checks alone and admitted as sent, since the
    /// metrics app checks its allowlists and credential itself and reads no body.
    pub async fn admit(
        self: Arc<Self>,
        request: Request,
    ) -> Result<Request, (Box<Request>, Reason)> {
        let (mut parts, body) = request.into_parts();
        let verified = self.verified_reads() && checks::is_messages(&parts);
        if self.is_scrape(&parts) {
            return match checks::SCRAPE.iter().find_map(|check| check(&self, &parts)) {
                Some(reason) => Err(refuse(parts, body, reason)),
                None => Ok(Request::from_parts(parts, body)),
            };
        }
        if let Some(reason) = checks::HEAD.iter().find_map(|check| check(&self, &parts)) {
            return Err(refuse(parts, body, reason));
        }
        if request_allowlist::check_allowlists(
            &self.allowlists,
            parts.uri.path(),
            &parts.headers,
            &parts.extensions,
        )
        .is_err()
        {
            return Ok(Request::from_parts(parts, body));
        }
        let authenticating = Instant::now();
        let body_first = self.auth.reads_model(&parts);
        let (body, read_first) = match body_first {
            true => {
                self.fields(&parts, body, self.unauthenticated_body_limit)
                    .await
            }
            false => (body, None),
        };
        let model = read_first.as_ref().map_or(Model::Unread, model_from_body);
        let authenticated = match self.auth.authenticate_parts(&parts, model).await {
            Err(AuthError::KeyUnread) if verified => {
                Ok(Authenticated::from(Caller::database_unavailable()))
            }
            authenticated => authenticated,
        };
        if verified
            && let Err(error) = &authenticated
            && (!body_first || matches!(error, AuthError::DatabaseFault))
            && !matches!(error, AuthError::NeedsPython | AuthError::Unavailable(_))
        {
            return Ok(rejected(parts, body, error.clone()));
        }
        if let Some(reason) = checks::CALLER
            .iter()
            .find_map(|check| check(&self, &parts, &authenticated))
        {
            return Err(refuse(parts, body, reason));
        }
        let (body, fields) = match read_first {
            Some(fields) => (body, Some(fields)),
            None => self.fields(&parts, body, MAX_BODY_BYTES).await,
        };
        let Some(mut fields) = fields else {
            return Err(refuse(
                parts,
                body,
                Reason::new(Refused::Body, "unreadable"),
            ));
        };
        if let Some(reason) = checks::body_fields(&self, &fields) {
            return Err(refuse(parts, body, reason));
        }
        let caller = authenticated.as_ref().ok();
        let team_id =
            caller.and_then(|caller| caller.affiliation.holder.team().map(|team| team.id()));
        if let Some(team_id) = team_id
            && caller.is_some_and(|caller| matches!(caller.credential, Credential::Jwt { .. }))
            && let Model::Named(Some(model)) = model_from_body(&fields)
            && host::auth::resolved_by_team(&self.router, team_id, model)
        {
            return Err(refuse(
                parts,
                body,
                Reason::new(Refused::Credential, "team_owned_deployment"),
            ));
        }
        if let Some(reason) = checks::model(&self, &fields, team_id) {
            return Err(refuse(parts, body, reason));
        }
        if let Some(caller) = caller
            && let Err(denial) = self.model_access(caller, &fields)
        {
            if !verified {
                return Err(refuse(
                    parts,
                    body,
                    Reason::new(Refused::Credential, "models"),
                ));
            }
            let mut request = rejected(parts, body, AuthError::Forbidden(None));
            if let Some(denial) = denial {
                request.extensions_mut().insert(ModelRefused(denial));
            }
            return Ok(request);
        }
        let over_its_caller = caller.and_then(|caller| {
            self.access_group_budget(caller)
                .or_else(|| self.unpriced_reason(caller, &fields))
                .or_else(|| token_estimate(caller, parts.uri.path(), &mut fields))
        });
        if let Some(reason) = over_its_caller {
            return Err(refuse(parts, body, reason));
        }
        let authenticated = match authenticated {
            Ok(caller) => match self.with_end_user(caller, &fields).await {
                Ok(caller) => Some(caller),
                Err(EndUserError::Reject(error)) => return Ok(rejected(parts, body, error)),
                Err(EndUserError::Forward(reason)) => return Err(refuse(parts, body, reason)),
            },
            Err(_) => None,
        };
        if authenticated.is_some()
            && let Some(reason) = self.customer_apps().await
        {
            return Err(refuse(parts, body, reason));
        }
        if let Some(owed) = authenticated
            .as_ref()
            .and_then(host::auth::caller_owed_sign_in)
            && !Box::pin(owed.settle()).await
        {
            let reason = Reason::new(Refused::Credential, "sign_in");
            return Err(refuse(parts, body, reason));
        }
        if let Some(caller) = authenticated {
            let auth_latency = authenticating.elapsed();
            if let Some(reason) = self.fleet_budget(&caller).await {
                return Err(refuse(parts, body, reason));
            }
            if let Some(services) = &self.services {
                crate::services::authenticated(services, &caller, auth_latency);
            }
            parts.extensions.insert(Preauthenticated(Ok(caller)));
        }
        parts.extensions.insert(JsonObject(fields));
        Ok(Request::from_parts(parts, body))
    }
}

#[cfg(test)]
mod tests {
    use axum::http::Method;
    use futures_util::StreamExt;
    use rstest::rstest;
    use serde_json::{Map, json};

    use super::*;
    use litellm_callbacks_prometheus::{exposition, store::Store};

    use crate::host::auth::{AuthStore, jwt, keys};

    const CONFIG: &str = "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: provider-key\n  - model_name: gpt\n    litellm_params:\n      model: openai/gpt-5.5\n      api_key: provider-key\ngeneral_settings:\n  master_key: gateway-key\n";
    const MASTER_KEY: (&str, &str) = ("authorization", "Bearer gateway-key");

    fn admit() -> Arc<Admit> {
        let config = Config::from_yaml(CONFIG).unwrap();
        let deployed = vec![
            ("claude".to_owned(), Ok(LlmProviders::Anthropic)),
            ("gpt".to_owned(), Ok(LlmProviders::Openai)),
        ];
        Arc::new(Admit::over(&config, deployed))
    }

    /// The answer `admit` gives a request, `None` when it is admitted.
    async fn refusal(admit: Admit, request: Request) -> Option<Reason> {
        Arc::new(admit)
            .admit(request)
            .await
            .err()
            .map(|(_, reason)| reason)
    }

    fn scraping(yaml: &str, server_root_path: &str, upstream: Option<&str>) -> Admit {
        let config = Config::from_yaml(yaml).unwrap();
        Admit {
            environment: Environment {
                server_root_path: server_root_path.to_owned(),
                litellm_forward_upstream: upstream.map(str::to_owned),
                ..Environment::default()
            },
            ..Admit::over(&config, Vec::new())
        }
    }

    const LOGGED: &str = "litellm_settings:\n  callbacks: [prometheus]\ngeneral_settings:\n  master_key: gateway-key\n";
    const UNLOGGED: &str = "general_settings:\n  master_key: gateway-key\n";
    const UNHONORED: &str = "litellm_settings:\n  callbacks: [prometheus]\n  success_callback: [langfuse]\ngeneral_settings:\n  master_key: gateway-key\n";
    const ADDRESSES: &str = "litellm_settings:\n  callbacks: [prometheus]\ngeneral_settings:\n  master_key: gateway-key\n  allowed_ips: [10.0.0.1]\n";
    const OPEN_ADDRESSES: &str = "litellm_settings:\n  callbacks: [prometheus]\n  require_auth_for_metrics_endpoint: false\ngeneral_settings:\n  master_key: gateway-key\n  allowed_ips: [10.0.0.1]\n";
    const PYTHON: Option<&str> = Some("http://python:4000");

    #[rstest]
    #[case::bare(LOGGED, "", "/metrics", None, None)]
    #[case::trailing_slash(LOGGED, "", "/metrics/", None, None)]
    #[case::under_the_root_path(LOGGED, "/api", "/api/metrics/", None, None)]
    #[case::root_path_without_it(LOGGED, "/api", "/metrics", None, None)]
    #[case::in_front_of_python(
        LOGGED,
        "",
        "/metrics/",
        PYTHON,
        Some(Reason::new(Refused::Route, "/metrics"))
    )]
    #[case::without_the_logger(
        UNLOGGED,
        "",
        "/metrics/",
        None,
        Some(Reason::new(Refused::Route, "unserved_route"))
    )]
    #[case::with_a_setting_the_gateway_does_not_honor(
        UNHONORED,
        "",
        "/metrics/",
        None,
        Some(Reason::new(Refused::Settings, "litellm_settings.success_callback"))
    )]
    #[tokio::test]
    async fn a_scrape_is_admitted_standalone_when_the_logger_is_registered(
        #[case] yaml: &str,
        #[case] server_root_path: &str,
        #[case] path: &str,
        #[case] upstream: Option<&str>,
        #[case] expected: Option<Reason>,
    ) {
        let request = Request::get(path).body(Body::empty()).unwrap();
        assert_eq!(
            refusal(scraping(yaml, server_root_path, upstream), request).await,
            expected
        );
    }

    #[rstest]
    #[case::checked_by_address(
        ADDRESSES,
        Some(Reason::new(Refused::Headers, "general_settings.allowed_ips"))
    )]
    #[case::not_authenticated(OPEN_ADDRESSES, None)]
    #[case::no_address_allowlist(LOGGED, None)]
    #[tokio::test]
    async fn a_scrape_forwarded_for_a_client_is_left_to_python_when_its_address_is_checked(
        #[case] yaml: &str,
        #[case] expected: Option<Reason>,
    ) {
        let request = Request::get("/metrics/")
            .header("x-forwarded-for", "10.0.0.1")
            .body(Body::empty())
            .unwrap();
        assert_eq!(refusal(scraping(yaml, "", None), request).await, expected);
    }

    const VIRTUAL_KEY: (&str, &str) = ("authorization", "Bearer sk-virtual");

    /// What the database holds for [`VIRTUAL_KEY`], the only key it holds.
    #[derive(Clone, Copy)]
    enum Stored {
        Active,
        Revoked,
        Unserved,
        Unreachable,
    }

    /// The admit over a database storing the key as `stored` says, with that database.
    async fn holding(
        stored: Stored,
        services: Option<Arc<Services>>,
    ) -> (Arc<Admit>, Option<keys::Held>) {
        let columns = match stored {
            Stored::Active => Some(json!({})),
            Stored::Revoked => Some(json!({"blocked": true})),
            Stored::Unserved => Some(json!({"soft_budget_cooldown": true})),
            Stored::Unreachable => None,
        };
        let held = match columns {
            Some(columns) => Some(keys::Held::holding("sk-virtual", columns).await),
            None => None,
        };
        let database = held
            .as_ref()
            .map_or_else(keys::unreachable, keys::Held::database);
        let config = Config::from_yaml(CONFIG).unwrap();
        let admit = Arc::new(Admit {
            auth: host::auth::auth(
                &config,
                Some(Arc::new(AuthStore::new(keys::memory_cache(), database))),
                false,
            ),
            services,
            ..Admit::over(
                &config,
                vec![("claude".to_owned(), Ok(LlmProviders::Anthropic))],
            )
        });
        (admit, held)
    }

    #[rstest]
    #[case::active(Stored::Active, VIRTUAL_KEY, None)]
    #[case::revoked(Stored::Revoked, VIRTUAL_KEY, Some("invalid_token"))]
    #[case::holding_what_the_rust_app_does_not_serve(
        Stored::Unserved,
        VIRTUAL_KEY,
        Some("needs_python")
    )]
    #[case::unreadable(Stored::Unreachable, VIRTUAL_KEY, Some("unavailable"))]
    #[case::unknown(
        Stored::Active,
        ("authorization", "Bearer sk-someone-else"),
        Some("invalid_token")
    )]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_virtual_key_is_admitted_only_when_the_rust_app_authenticates_it(
        #[case] stored: Stored,
        #[case] credential: (&str, &str),
        #[case] over: Option<&str>,
    ) {
        let (admit, _held) = holding(stored, None).await;

        let refused = admit
            .admit(messages(&[credential], "claude"))
            .await
            .err()
            .map(|(_, reason)| (reason.why, reason.over));
        assert_eq!(refused, over.map(|over| (Refused::Credential, over.into())));
    }

    /// A metrics store with `prometheus_system`'s families registered, and the recorder into it.
    fn recording() -> (Arc<Store>, Arc<Services>) {
        let store = Arc::new(
            litellm_callbacks_prometheus::families::default_store(
                litellm_callbacks_prometheus::SeriesLimits::default(),
                Box::new(litellm_callbacks_prometheus::ManualClock::default()),
                None,
                false,
            )
            .unwrap(),
        );
        let services = Arc::new(Services::register(store.clone()).unwrap());
        (store, services)
    }

    /// The `auth` requests counted and latencies observed, as `/metrics` writes them, or nothing
    /// for a series never recorded.
    fn auth_calls(store: &Store) -> (Option<String>, Option<String>) {
        let text = exposition::render(
            store,
            &exposition::Scrape {
                names: Vec::new(),
                is_created_written: false,
            },
        );
        let value = |series: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(&format!("{series}{{auth=\"auth\"}} ")))
                .map(str::to_owned)
        };
        (
            value("litellm_auth_total_requests_total"),
            value("litellm_auth_latency_count"),
        )
    }

    #[rstest]
    #[case::a_virtual_key(Stored::Active, VIRTUAL_KEY, Some("2.0"))]
    #[case::the_master_key(Stored::Active, MASTER_KEY, Some("2.0"))]
    #[case::a_revoked_key(Stored::Revoked, VIRTUAL_KEY, None)]
    #[case::an_unknown_key(Stored::Active, ("authorization", "Bearer sk-someone-else"), None)]
    #[case::a_key_left_to_python(Stored::Unserved, VIRTUAL_KEY, None)]
    #[tokio::test(flavor = "multi_thread")]
    async fn prometheus_system_records_auth_once_for_each_request_a_key_is_admitted_on(
        #[case] stored: Stored,
        #[case] credential: (&str, &str),
        #[case] expected: Option<&str>,
    ) {
        let (store, services) = recording();
        let (admit, _held) = holding(stored, Some(services)).await;

        let _ = admit.clone().admit(messages(&[credential], "claude")).await;
        let _ = admit.admit(messages(&[credential], "claude")).await;

        let expected = expected.map(str::to_owned);
        assert_eq!(auth_calls(&store), (expected.clone(), expected));
    }

    #[rstest]
    #[case::acting_as_itself(json!({"scope": "litellm_proxy_admin"}), None)]
    #[case::mapped_to_a_virtual_key(json!({"client_id": "svc-virtual"}), Some("1.0"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn prometheus_system_records_auth_for_a_jwt_only_when_it_maps_to_a_virtual_key(
        #[case] claims: Value,
        #[case] expected: Option<&str>,
    ) {
        let jwks = jwt::serve_jwks().await;
        let held = keys::Held::holding("sk-virtual", json!({})).await;
        held.mapping("", "client_id", "svc-virtual", "sk-virtual")
            .await;
        let config = Config::from_yaml(&format!(
            "{CONFIG}  enable_jwt_auth: true\n  litellm_jwtauth:\n    admin_allowed_routes: [/v1/messages]\n    virtual_key_claim_field: client_id\n"
        ))
        .unwrap();
        let jwks_url = jwks.url.clone();
        let environment =
            move |name: &str| (name == "JWT_PUBLIC_KEY_URL").then(|| jwks_url.clone());
        let (store, services) = recording();
        let admit = Arc::new(Admit {
            auth: host::auth::auth_over(
                &config,
                Some(Arc::new(AuthStore::new(
                    keys::memory_cache(),
                    held.database(),
                ))),
                false,
                Some(Arc::new(host::auth::JwtIo::new(
                    litellm_http::Client::for_test(),
                ))),
                true,
                &environment,
                None,
            ),
            services: Some(services),
            ..Admit::over(
                &config,
                vec![("claude".to_owned(), Ok(LlmProviders::Anthropic))],
            )
        });
        let token = jwt::issue(claims.as_object().unwrap(), 3600);
        let bearer = format!("Bearer {token}");

        let admitted = admit
            .admit(messages(&[("authorization", &bearer)], "claude"))
            .await;

        let expected = expected.map(str::to_owned);
        assert_eq!(
            (admitted.is_ok(), auth_calls(&store)),
            (true, (expected.clone(), expected))
        );
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn prometheus_system_records_auth_once_for_a_request_admit_and_its_route_both_serve() {
        let upstream = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 5}
            })))
            .mount(&upstream)
            .await;
        let served = format!(
            "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_base: {}\n      api_key: provider-key\ngeneral_settings:\n  master_key: gateway-key\n",
            upstream.uri()
        );
        let served = Config::from_yaml(&served).unwrap();
        let (store, services) = recording();
        let state = AppState {
            services: Some(services),
            ..AppState::build(&served, &Environment::default())
                .await
                .unwrap()
        };
        let admit = Arc::new(Admit::new(
            &served,
            &state,
            StoredConfig::Unused,
            Companion::Alone,
        ));

        let admitted = admit
            .admit(messages(&[MASTER_KEY], "claude"))
            .await
            .unwrap();
        let response = tower::ServiceExt::oneshot(crate::router(state, &served), admitted)
            .await
            .unwrap();

        assert_eq!(
            (response.status(), auth_calls(&store)),
            (
                axum::http::StatusCode::OK,
                (Some("1.0".to_owned()), Some("1.0".to_owned()))
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn budgeted_messages_go_to_python_once_replication_is_configured_even_with_capture_paused()
     {
        let token = VIRTUAL_KEY.1.strip_prefix("Bearer ").unwrap();
        let db = keys::Held::holding(token, json!({"max_budget": 10.0})).await;
        let config =
            Config::from_yaml(&format!("{CONFIG}  disable_budget_reservation: true\n")).unwrap();
        let admit = Arc::new(Admit {
            auth: host::auth::auth(
                &config,
                Some(Arc::new(AuthStore::new(
                    keys::memory_cache(),
                    db.database(),
                ))),
                true,
            ),
            spend_logs: Some(SpendLogRepository::new(db.database())),
            ..Admit::over(
                &config,
                vec![("claude".to_owned(), Ok(LlmProviders::Anthropic))],
            )
        });

        assert!(
            admit
                .clone()
                .admit(messages(&[VIRTUAL_KEY], "claude"))
                .await
                .is_ok()
        );
        db.execute(
            r#"ALTER TABLE "LiteLLM_SpendLogReplication" RENAME TO "ReplicationNotYetMigrated""#,
        )
        .await;
        assert!(
            !SpendLogRepository::new(db.database())
                .replication_configured()
                .await
                .unwrap()
        );
        db.execute(
            r#"ALTER TABLE "ReplicationNotYetMigrated" RENAME TO "LiteLLM_SpendLogReplication""#,
        )
        .await;
        db.insert_named(
            "LiteLLM_SpendLogReplication",
            &json!({
                "id": 1,
                "region": "eu",
                "enabled": false,
                "request_id_hmac_pads": format!("\\x{}", "00".repeat(128)),
            }),
        )
        .await;
        db.insert_named(
            "LiteLLM_FleetBudgetSpend",
            &json!({
                "request_id": "peer-request",
                "source_region": "us",
                "api_key": litellm_gateway_auth_core::Token::new(token).hash().as_str(),
                "spend": 11.0,
                "startTime": "2026-11-29T08:00:00",
                "created_at": "2026-11-29T08:00:00",
                "updated_at": "2026-11-29T08:00:00",
            }),
        )
        .await;
        let (_, reason) = admit
            .clone()
            .admit(messages(&[VIRTUAL_KEY], "claude"))
            .await
            .unwrap_err();
        assert_eq!(
            reason,
            Reason::new(Refused::Settings, "spend_log_replication")
        );
        assert!(admit.admit(messages(&[MASTER_KEY], "claude")).await.is_ok());
    }

    fn messages(headers: &[(&str, &str)], model: &str) -> Request {
        headers
            .iter()
            .fold(Request::post("/v1/messages"), |request, (name, value)| {
                request.header(*name, *value)
            })
            .body(Body::from(format!(
                r#"{{"model":"{model}","max_tokens":8,"messages":[]}}"#
            )))
            .unwrap()
    }

    #[rstest]
    #[case::over_its_caller("Bearer sk-someone-else", "claude", Refused::Credential)]
    #[case::over_its_body("Bearer gateway-key", "claude\",\"user\":\"end-user", Refused::Body)]
    #[case::over_a_body_that_is_not_json("Bearer gateway-key", "claude\"}}", Refused::Body)]
    #[case::over_its_model("Bearer gateway-key", "gpt", Refused::Model)]
    #[tokio::test]
    async fn a_refused_request_comes_back_as_the_client_sent_it(
        #[case] authorization: &str,
        #[case] model: &str,
        #[case] why: Refused,
    ) {
        let sent = format!(r#"{{"model":"{model}","max_tokens":8,"messages":[]}}"#);
        let request = Request::post("/v1/messages?beta=true")
            .header("authorization", authorization)
            .header("x-litellm-call-id", "abc")
            .body(Body::from(sent.clone()))
            .unwrap();

        let (returned, refused) = admit().admit(request).await.unwrap_err();

        assert_eq!(
            (
                refused.why,
                returned.method(),
                returned.uri().to_string().as_str(),
                returned.headers().len(),
                returned.headers()["x-litellm-call-id"].to_str().unwrap(),
                returned.extensions().len(),
            ),
            (why, &Method::POST, "/v1/messages?beta=true", 2, "abc", 0)
        );
        let body = axum::body::to_bytes(returned.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body, sent);
    }

    #[rstest]
    #[case::a_jwt("Bearer header.claims.signature", true)]
    #[case::a_virtual_key("Bearer sk-someone-else", false)]
    #[tokio::test]
    async fn only_a_jwt_has_its_body_read_before_its_caller_is_refused(
        #[case] authorization: &str,
        #[case] read: bool,
    ) {
        let config = Config::from_yaml(&format!("{CONFIG}  enable_jwt_auth: true\n")).unwrap();
        let admit = Arc::new(Admit {
            auth: host::auth::auth_over(&config, None, false, None, true, &|_: &str| None, None),
            ..Admit::over(&config, Vec::new())
        });
        let polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body = {
            let polled = polled.clone();
            Body::from_stream(futures_util::stream::once(async move {
                polled.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok::<_, std::io::Error>(r#"{"model":"claude"}"#)
            }))
        };
        let request = Request::post("/v1/messages")
            .header("authorization", authorization)
            .body(body)
            .unwrap();

        let (_, refused) = admit.admit(request).await.unwrap_err();

        assert_eq!(
            (
                refused.why,
                polled.load(std::sync::atomic::Ordering::SeqCst)
            ),
            (Refused::Credential, read)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_jwt_that_is_not_verified_yet_has_its_body_read_only_to_the_request_size_limit() {
        const CHUNK: usize = 1024;
        let config = Config::from_yaml(&format!("{CONFIG}  enable_jwt_auth: true\n")).unwrap();
        let admit = Arc::new(Admit {
            auth: host::auth::auth_over(&config, None, false, None, true, &|_: &str| None, None),
            unauthenticated_body_limit: 2 * CHUNK,
            ..Admit::over(&config, Vec::new())
        });
        let pulled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let chunks = {
            let pulled = pulled.clone();
            futures_util::stream::iter(0..10).map(move |_| {
                pulled.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok::<_, std::io::Error>(vec![b' '; CHUNK])
            })
        };
        let request = Request::post("/v1/messages")
            .header("authorization", "Bearer header.claims.signature")
            .body(Body::from_stream(chunks))
            .unwrap();

        let (returned, refused) = admit.admit(request).await.unwrap_err();

        let read = pulled.load(std::sync::atomic::Ordering::SeqCst);
        let sent_on = axum::body::to_bytes(returned.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            (refused.why, read, sent_on.len()),
            (Refused::Credential, 3, 10 * CHUNK)
        );
    }

    #[rstest]
    #[case::an_end_user("\tend-user ", Some("end-user"))]
    #[case::nobody(" ", None)]
    #[tokio::test]
    async fn an_admitted_request_carries_the_end_user_its_body_names(
        #[case] user_id: &str,
        #[case] end_user_id: Option<&str>,
    ) {
        let sent = json!({"model": "claude", "max_tokens": 8, "messages": [],
            "metadata": {"user_id": user_id}});
        let request = Request::post("/v1/messages")
            .header(MASTER_KEY.0, MASTER_KEY.1)
            .body(Body::from(sent.to_string()))
            .unwrap();

        let admitted = admit().admit(request).await.unwrap();

        let caller = admitted.extensions().get::<Preauthenticated<RustRows>>();
        assert_eq!(
            caller.map(|caller| {
                let end_user = caller.0.as_ref().ok()?.end_user.as_ref();
                end_user.and_then(|end_user| end_user.end_user_id.as_deref())
            }),
            Some(end_user_id)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_admitted_request_keeps_its_body_and_carries_it_parsed() {
        let sent = r#"{"model":"claude","max_tokens":8,"messages":[]}"#;

        let admitted = admit()
            .admit(messages(&[MASTER_KEY], "claude"))
            .await
            .unwrap();

        let parsed = admitted
            .extensions()
            .get::<JsonObject>()
            .map(|body| &body.0);
        assert_eq!(
            parsed,
            serde_json::from_str::<Map<String, Value>>(sent)
                .ok()
                .as_ref()
        );
        let body = axum::body::to_bytes(admitted.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body, sent);
    }
}
