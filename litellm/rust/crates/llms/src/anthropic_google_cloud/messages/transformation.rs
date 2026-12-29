//! Claude on Google Cloud: the first-party Anthropic Messages API at `claude.googleapis.com`,
//! addressed to a project's workspace and authenticated by a Google access token.

use litellm_auth::{CredentialPlacement, ParamKind, ParamSpec, WorkspaceId};
use litellm_env::resolve_non_empty;
use litellm_host::interceptors::RetriedRequest;
use litellm_http::request::without_headers;
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest},
    providers::anthropic::MESSAGES_PATH,
};
use litellm_python_compat::urllib::urlsplit;
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde_json::Value;

use crate::{
    Error,
    anthropic::messages::{
        handler::shape_anthropic_messages_request,
        transformation::{
            ANTHROPIC_MESSAGES_CONFIG, drop_sampling_params_removed_by_requested_version,
        },
    },
    base_llm::{
        auth::{AuthScheme, GoogleLogin, Headers, LoggedIn, ValidatedEnvironment},
        messages::{
            context::{MessagesShapeOptions, MessagesTransformContext},
            tools::ToolCustomField,
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
    },
};

const PROVIDER: &str = "Claude on Google Cloud";
const HOST: &str = "https://claude.googleapis.com";
const LOCATION: &str = "global";
const PROJECT_ENV: &str = "ANTHROPIC_GOOGLE_CLOUD_PROJECT";
const WORKSPACE_ENV: &str = "ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID";
const BASE_ENV: &str = "ANTHROPIC_GOOGLE_CLOUD_BASE_URL";
const ROUTE_HEADERS: [&str; 3] = ["x-api-key", "authorization", "anthropic-workspace-id"];

/// Set on a call whose client chose its own `api_base`, which must bring its own token.
pub const CLIENT_CHOSE_API_BASE: &str = "anthropic_disable_workload_identity_federation";

static PROJECT: ParamSpec = ParamSpec {
    setting: "project",
    kind: ParamKind::Credential,
    wire: &["vertex_project"],
    module_global: None,
    env: &[PROJECT_ENV],
};

static WORKSPACE: ParamSpec = ParamSpec {
    setting: "workspace",
    kind: ParamKind::Credential,
    wire: &["workspace_id"],
    module_global: None,
    env: &[WORKSPACE_ENV],
};

static ACCESS_TOKEN: ParamSpec = ParamSpec {
    setting: "access token for a custom api_base",
    kind: ParamKind::Credential,
    wire: &["api_key"],
    module_global: None,
    env: &[],
};

pub struct AnthropicGoogleCloudMessagesConfig;

pub const ANTHROPIC_GOOGLE_CLOUD_MESSAGES_CONFIG: AnthropicGoogleCloudMessagesConfig =
    AnthropicGoogleCloudMessagesConfig;

impl MessagesEndpoint for AnthropicGoogleCloudMessagesConfig {
    fn select_endpoint(
        &self,
        params: LitellmParams,
        _model: &str,
        logged_in: LoggedIn,
        _supported_regions: &[String],
        env: &dyn Fn(&str) -> Option<String>,
    ) -> LitellmParams {
        let deployment = Deployment::new(&params, env);
        let api_base = deployment
            .configured_base(params.api_base.as_deref(), env)
            .or_else(|| deployment.invoke_base(logged_in.project.as_deref()).ok());
        LitellmParams { api_base, ..params }
    }

    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        params: &LitellmParams,
        _stream: bool,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        let deployment = Deployment::new(params, env);
        let api_base = api_base
            .filter(|base| !base.is_empty())
            .or(params.api_base.as_deref());
        let base = match deployment.configured_base(api_base, env) {
            Some(base) => base,
            None => deployment.invoke_base(None)?,
        };
        Ok(messages_url(&base))
    }
}

impl MessagesAuth for AnthropicGoogleCloudMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[PROJECT_ENV, WORKSPACE_ENV, BASE_ENV]
    }

    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        _optional_params: &MessagesOptionalParams,
        params: &LitellmParams,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let deployment = Deployment::new(params, env);
        let configured = deployment.configured_base(params.api_base.as_deref(), env);
        if configured.is_none() {
            deployment.required_workspace()?;
        }
        let token = api_key
            .filter(|token| !token.is_empty())
            .map(SecretValue::new);
        let auth = match token {
            Some(token) if configured.is_some() || deployment.project.is_some() => {
                AuthScheme::Credential {
                    placement: CredentialPlacement::Bearer,
                    secret: token,
                }
            }
            token => AuthScheme::GoogleLogin(Box::new(deployment.login(
                configured.as_deref(),
                params,
                token,
            )?)),
        };
        Ok(ValidatedEnvironment {
            headers: without_headers(headers, &ROUTE_HEADERS),
            auth,
        })
    }
}

impl MessagesDialect for AnthropicGoogleCloudMessagesConfig {
    fn filters_beta_headers(&self) -> bool {
        false
    }

    fn supports_message_threads(&self) -> bool {
        true
    }

    fn supports_resumption(&self) -> bool {
        true
    }

    fn shape_request(
        &self,
        request: MessagesRequest,
        options: MessagesShapeOptions,
    ) -> Result<MessagesRequest, Error> {
        shape_anthropic_messages_request(request, options)
    }

    fn without_dropped_thinking(
        &self,
        request: MessagesRequest,
        context: &MessagesTransformContext,
    ) -> MessagesRequest {
        ANTHROPIC_MESSAGES_CONFIG.without_dropped_thinking(request, context)
    }

    fn tool_custom_field(&self, model: &str) -> ToolCustomField {
        ANTHROPIC_MESSAGES_CONFIG.tool_custom_field(model)
    }

    fn transform_anthropic_messages_request(
        &self,
        request: MessagesRequest,
        context: &MessagesTransformContext,
    ) -> Result<MessagesRequest, Error> {
        ANTHROPIC_MESSAGES_CONFIG.transform_anthropic_messages_request(request, context)
    }

    fn request_body(
        &self,
        request: MessagesRequest,
        headers: &Headers,
        _url: &str,
        drop_params: bool,
    ) -> Result<MessagesRequest, Error> {
        drop_sampling_params_removed_by_requested_version(request, headers, drop_params)
    }

    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        ANTHROPIC_MESSAGES_CONFIG.default_headers()
    }

    fn request_headers(&self, headers: Headers, request: &MessagesRequest) -> Headers {
        ANTHROPIC_MESSAGES_CONFIG.request_headers(headers, request)
    }

    fn finalize_request(
        &self,
        request: MessagesRequest,
        headers: Headers,
        context: &MessagesTransformContext,
    ) -> Result<(MessagesRequest, Headers), Error> {
        ANTHROPIC_MESSAGES_CONFIG.finalize_request(request, headers, context)
    }
}

impl MessagesReply for AnthropicGoogleCloudMessagesConfig {
    fn retry_after_http_error(
        &self,
        status: u16,
        error_text: &str,
        request_body: &Value,
        context: &MessagesTransformContext,
    ) -> Option<RetriedRequest> {
        ANTHROPIC_MESSAGES_CONFIG.retry_after_http_error(status, error_text, request_body, context)
    }
}

/// The project and workspace a call is addressed to, from its params, then the environment.
struct Deployment {
    project: Option<String>,
    workspace: Option<String>,
    names_its_target: bool,
}

impl Deployment {
    fn new(params: &LitellmParams, env: &dyn Fn(&str) -> Option<String>) -> Self {
        let project = non_empty(params.vertex.vertex_project.as_deref());
        let named_workspace = match &params.claude_platform.workspace_id {
            Some(WorkspaceId::Text(workspace)) => Some(workspace.clone()),
            Some(WorkspaceId::Number(workspace)) => Some(workspace.to_string()),
            None => None,
        };
        let workspace = non_empty(named_workspace.as_deref());
        Self {
            names_its_target: project.is_some() || workspace.is_some(),
            project: resolve_non_empty(project, env, PROJECT.env),
            workspace: resolve_non_empty(workspace, env, WORKSPACE.env),
        }
    }

    fn configured_base(
        &self,
        api_base: Option<&str>,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Option<String> {
        match non_empty(api_base) {
            Some(base) => Some(base.to_owned()),
            None if self.names_its_target => None,
            None => resolve_non_empty(None, env, &[BASE_ENV]),
        }
    }

    fn required_workspace(&self) -> Result<&str, Error> {
        self.workspace
            .as_deref()
            .ok_or_else(|| Error::Auth(WORKSPACE.missing(PROVIDER)))
    }

    fn invoke_base(&self, credentials_project: Option<&str>) -> Result<String, Error> {
        let workspace = self.required_workspace()?;
        let project = self
            .project
            .as_deref()
            .or(credentials_project)
            .ok_or_else(|| Error::Auth(PROJECT.missing(PROVIDER)))?;
        Ok(format!(
            "{HOST}/v1/projects/{project}/locations/{LOCATION}/workspaces/{workspace}/invoke"
        ))
    }

    fn login(
        &self,
        configured_base: Option<&str>,
        params: &LitellmParams,
        token: Option<SecretValue>,
    ) -> Result<GoogleLogin, Error> {
        let client_chose_base = params.extra.get(CLIENT_CHOSE_API_BASE) == Some(&Value::Bool(true));
        if client_chose_base || configured_base.is_some_and(|base| !is_google_origin(base)) {
            return Err(Error::Auth(ACCESS_TOKEN.missing(PROVIDER)));
        }
        Ok(GoogleLogin {
            credentials: non_empty(params.vertex.vertex_credentials.as_deref())
                .map(SecretValue::new),
            project: self
                .project
                .clone()
                .or_else(|| project_in_url(configured_base?).map(str::to_owned)),
            token,
            missing_project: PROJECT.missing(PROVIDER),
        })
    }
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.is_empty())
}

fn project_in_url(url: &str) -> Option<&str> {
    let (_, named) = url.split_once("/projects/")?;
    let (project, _) = named.split_once('/')?;
    non_empty(Some(project))
}

fn is_google_origin(base: &str) -> bool {
    let (Ok(base), Ok(google)) = (url::Url::parse(base), url::Url::parse(HOST)) else {
        return false;
    };
    base.username().is_empty() && base.password().is_none() && base.origin() == google.origin()
}

fn messages_url(base: &str) -> String {
    let parts = urlsplit(base);
    let path = parts.path.trim_end_matches('/');
    let path = if path.ends_with(MESSAGES_PATH) {
        path.to_owned()
    } else {
        format!(
            "{}{MESSAGES_PATH}",
            path.strip_suffix("/v1").unwrap_or(path)
        )
    };
    parts.with(&path, parts.query)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn params(fields: Value) -> LitellmParams {
        let Value::Object(fields) = fields else {
            panic!("params are an object")
        };
        serde_json::from_value(Value::Object(
            [("model".to_owned(), json!("claude-opus-5-5"))]
                .into_iter()
                .chain(fields)
                .collect(),
        ))
        .unwrap()
    }

    fn env(set: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            set.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    fn validate(
        headers: &[(&str, &str)],
        api_key: Option<&str>,
        fields: Value,
        set: &'static [(&'static str, &'static str)],
    ) -> Result<ValidatedEnvironment, Error> {
        ANTHROPIC_GOOGLE_CLOUD_MESSAGES_CONFIG.validate_environment(
            headers
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
            api_key,
            "claude-opus-5-5",
            &MessagesOptionalParams::default(),
            &params(fields),
            &env(set),
        )
    }

    const PROXY: &str = "https://proxy.test";
    const TARGET: &[(&str, &str)] = &[
        (PROJECT_ENV, "env-project"),
        (WORKSPACE_ENV, "env-workspace"),
    ];
    const TARGET_WITH_BASE: &[(&str, &str)] = &[
        (PROJECT_ENV, "env-project"),
        (WORKSPACE_ENV, "env-workspace"),
        (BASE_ENV, "https://env.test"),
    ];

    #[rstest]
    #[case::origin("https://proxy.test", "https://proxy.test/v1/messages")]
    #[case::trailing_slash("https://proxy.test/", "https://proxy.test/v1/messages")]
    #[case::versioned("https://proxy.test/v1", "https://proxy.test/v1/messages")]
    #[case::whole_route("https://proxy.test/v1/messages/", "https://proxy.test/v1/messages")]
    #[case::invoke(
        "https://proxy.test/a/invoke",
        "https://proxy.test/a/invoke/v1/messages"
    )]
    #[case::query("https://proxy.test/a?key=1", "https://proxy.test/a/v1/messages?key=1")]
    fn the_messages_route_completes_a_base(#[case] base: &str, #[case] expected: &str) {
        assert_eq!(
            ANTHROPIC_GOOGLE_CLOUD_MESSAGES_CONFIG.get_complete_url(
                Some(base),
                "claude-opus-5-5",
                &LitellmParams::default(),
                false,
                &env(&[]),
            ),
            Ok(expected.to_owned())
        );
    }

    #[rstest]
    #[case::environment_target(json!({}), TARGET, "https://claude.googleapis.com/v1/projects/env-project/locations/global/workspaces/env-workspace/invoke/v1/messages")]
    #[case::environment_base_beats_environment_target(
        json!({}),
        TARGET_WITH_BASE,
        "https://env.test/v1/messages"
    )]
    #[case::named_project_beats_environment_base(json!({"vertex_project": "own"}), TARGET_WITH_BASE, "https://claude.googleapis.com/v1/projects/own/locations/global/workspaces/env-workspace/invoke/v1/messages")]
    #[case::named_workspace_beats_environment_base(json!({"workspace_id": "own"}), TARGET_WITH_BASE, "https://claude.googleapis.com/v1/projects/env-project/locations/global/workspaces/own/invoke/v1/messages")]
    #[case::numeric_workspace(json!({"workspace_id": 5}), TARGET, "https://claude.googleapis.com/v1/projects/env-project/locations/global/workspaces/5/invoke/v1/messages")]
    fn a_call_without_a_base_goes_to_its_workspace(
        #[case] fields: Value,
        #[case] set: &'static [(&'static str, &'static str)],
        #[case] expected: &str,
    ) {
        assert_eq!(
            ANTHROPIC_GOOGLE_CLOUD_MESSAGES_CONFIG.get_complete_url(
                None,
                "claude-opus-5-5",
                &params(fields),
                false,
                &env(set),
            ),
            Ok(expected.to_owned())
        );
    }

    #[rstest]
    fn the_login_names_the_project_of_the_url() {
        let set = env(&[(WORKSPACE_ENV, "env-workspace")]);
        let selected = ANTHROPIC_GOOGLE_CLOUD_MESSAGES_CONFIG.select_endpoint(
            params(json!({})),
            "claude-opus-5-5",
            LoggedIn {
                project: Some("login-project".into()),
                ..LoggedIn::default()
            },
            &[],
            &set,
        );
        assert_eq!(
            ANTHROPIC_GOOGLE_CLOUD_MESSAGES_CONFIG.get_complete_url(
                None,
                "claude-opus-5-5",
                &selected,
                false,
                &set
            ),
            Ok("https://claude.googleapis.com/v1/projects/login-project/locations/global/workspaces/env-workspace/invoke/v1/messages".to_owned())
        );
    }

    #[rstest]
    fn a_given_token_replaces_the_credentials_the_caller_sent() {
        let validated = validate(
            &[
                ("X-Api-Key", "caller"),
                ("authorization", "Bearer caller"),
                ("anthropic-workspace-id", "caller"),
                ("x-trace", "1"),
            ],
            Some("google-token"),
            json!({"api_base": PROXY}),
            &[],
        )
        .unwrap();
        assert_eq!(validated.headers, [("x-trace".to_owned(), "1".to_owned())]);
        assert!(matches!(
            validated.auth,
            AuthScheme::Credential { placement: CredentialPlacement::Bearer, secret }
                if secret.expose() == "google-token"
        ));
    }

    #[rstest]
    #[case::environment_project(json!({}), TARGET, Some("env-project"), None)]
    #[case::named_project(json!({"vertex_project": "own", "vertex_credentials": "/key.json"}), TARGET, Some("own"), Some("/key.json"))]
    #[case::project_of_a_google_base(
        json!({"api_base": "https://claude.googleapis.com/v1/projects/url-project/locations/global/workspaces/w/invoke"}),
        &[],
        Some("url-project"),
        None
    )]
    #[case::project_left_to_the_credentials(json!({"workspace_id": "own"}), &[], None, None)]
    fn a_call_without_a_token_logs_in(
        #[case] fields: Value,
        #[case] set: &'static [(&'static str, &'static str)],
        #[case] project: Option<&str>,
        #[case] credentials: Option<&str>,
    ) {
        let AuthScheme::GoogleLogin(login) = validate(&[], None, fields, set).unwrap().auth else {
            panic!("the call logs in to Google")
        };
        assert_eq!(login.project.as_deref(), project);
        assert_eq!(
            login.credentials.as_ref().map(|text| text.expose()),
            credentials
        );
        assert!(login.token.is_none());
    }

    #[rstest]
    #[case::no_workspace(Some("google-token"), json!({"vertex_project": "own"}), "workspace")]
    #[case::custom_base(None, json!({"api_base": PROXY}), "access token")]
    #[case::lookalike_host(
        None,
        json!({"api_base": "https://claude.googleapis.com.evil.test/v1"}),
        "access token"
    )]
    #[case::other_port(None, json!({"api_base": "https://claude.googleapis.com:8443"}), "access token")]
    #[case::plain_http(None, json!({"api_base": "http://claude.googleapis.com"}), "access token")]
    #[case::user_in_the_base(
        None,
        json!({"api_base": "https://user@claude.googleapis.com"}),
        "access token"
    )]
    #[case::base_the_client_chose(
        None,
        json!({"api_base": "https://claude.googleapis.com", CLIENT_CHOSE_API_BASE: true}),
        "access token"
    )]
    fn the_deployment_never_mints_for_an_endpoint_it_did_not_choose(
        #[case] api_key: Option<&str>,
        #[case] fields: Value,
        #[case] missing: &str,
    ) {
        let error = validate(&[], api_key, fields, &[]).unwrap_err();
        assert!(error.is_missing_credential());
        assert!(error.to_string().contains(missing), "{error}");
    }
}
