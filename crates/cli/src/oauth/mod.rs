//! The CLI side of the gateway's authorization server (`/.well-known/litellm-cli-auth`,
//! `/register`, `/authorize`, `/token`, `/revoke`, `/oauth/device_authorization`).

pub mod device;
pub mod pkce;

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use http::Method;
use litellm_client::{Client, ClientError, WriteOptions};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use url::Url;

use crate::store::{CredentialStore, StoreError, StoredCredentials};
use device::PollStep;
use pkce::Verifier;

const CONTRACT_PATH: &str = "/.well-known/litellm-cli-auth";
const REGISTER_PATH: &str = "/register";
const CALLBACK_PATH: &str = "/callback";
const SUPPORTED_CONTRACT: u32 = 1;
const CLIENT_NAME: &str = "litellm cli";
const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const LOGIN_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_CALLBACK_REQUESTS: usize = 8;
const MAX_REQUEST_HEAD: usize = 16 * 1024;
const EXPIRY_SKEW_SECONDS: u64 = 30;
/// What the CLI asks for: the management scopes only.
const SCOPE: &str = "admin:read admin:write";
const AGGREGATE_RESOURCE_PATH: &str = "/mcp";

#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error("not logged in")]
    NotLoggedIn,
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("the gateway's login contract is not usable: {0}")]
    Contract(String),
    #[error("the authorization callback was refused: {0}")]
    Callback(String),
    #[error("a request for a path other than the callback")]
    UnexpectedPath,
    #[error("the login was denied")]
    Denied,
    #[error("the device code expired; run `litellm login --device` again")]
    Expired,
    #[error("the login did not finish in time")]
    Timeout,
    #[error("io error: {0}")]
    Io(std::io::ErrorKind),
}

#[derive(Debug, Clone, Deserialize)]
pub struct CliAuthDiscovery {
    pub contract_version: u32,
    /// The public base URL of the gateway.
    pub issuer: String,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    pub device_authorization_endpoint: String,
    pub revocation_endpoint: String,
    pub code_challenge_methods_supported: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Registered {
    client_id: String,
}

#[derive(Debug, Deserialize)]
struct TokenReply {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    expires_in: u64,
}

#[derive(Debug, Deserialize)]
pub struct DeviceStart {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    #[serde(default)]
    pub verification_uri_complete: Option<String>,
    pub expires_in: u64,
    #[serde(default)]
    pub interval: Option<u64>,
}

pub fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The aggregate resource `{public_base}/mcp` (RFC 8707). The management API admits a CLI token only
/// when its audience is this resource, so both login flows ask for it.
pub fn aggregate_resource(discovery: &CliAuthDiscovery) -> String {
    format!(
        "{}{AGGREGATE_RESOURCE_PATH}",
        discovery.issuer.trim_end_matches('/')
    )
}

/// Reads the login contract; it must offer `S256` and be a version this CLI knows.
pub async fn discover(client: &Client) -> Result<CliAuthDiscovery, AuthError> {
    let found: CliAuthDiscovery = client
        .request_json(
            Method::GET,
            CONTRACT_PATH,
            None::<&()>,
            &WriteOptions::default(),
        )
        .await?;
    check_discovery(&found)?;
    Ok(found)
}

pub fn check_discovery(found: &CliAuthDiscovery) -> Result<(), AuthError> {
    if found.contract_version != SUPPORTED_CONTRACT {
        return Err(AuthError::Contract(format!(
            "contract version {} is not supported",
            found.contract_version
        )));
    }
    if !found
        .code_challenge_methods_supported
        .iter()
        .any(|m| m == "S256")
    {
        return Err(AuthError::Contract(
            "the gateway does not offer S256".into(),
        ));
    }
    Ok(())
}

/// The path (and query) of an endpoint URL the gateway named. An endpoint on another origin is
/// refused: tokens and codes go only to the gateway the user pointed the CLI at.
pub fn endpoint_path(base: &Url, endpoint: &str) -> Result<String, AuthError> {
    let url =
        Url::parse(endpoint).map_err(|_| AuthError::Contract("an endpoint is not a url".into()))?;
    if url.origin() != base.origin() {
        return Err(AuthError::Contract(
            "an endpoint is on another origin than the gateway".into(),
        ));
    }
    Ok(match url.query() {
        Some(query) => format!("{}?{query}", url.path()),
        None => url.path().to_owned(),
    })
}

async fn register(client: &Client, redirect_uri: &str, device: bool) -> Result<String, AuthError> {
    let mut grants = vec!["authorization_code", "refresh_token"];
    if device {
        grants.push(DEVICE_GRANT);
    }
    let body = json!({
        "client_name": CLIENT_NAME,
        "redirect_uris": [redirect_uri],
        "grant_types": grants,
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    });
    let registered: Registered = client
        .request_json(
            Method::POST,
            REGISTER_PATH,
            Some(&body),
            &WriteOptions::default(),
        )
        .await?;
    Ok(registered.client_id)
}

fn credentials(
    client_id: String,
    reply: TokenReply,
    previous_subject: Option<String>,
) -> StoredCredentials {
    StoredCredentials {
        client_id,
        access_token: SecretValue::new(reply.access_token),
        refresh_token: reply.refresh_token.map(SecretValue::new),
        expires_at: now_seconds() + reply.expires_in,
        subject: previous_subject.unwrap_or_default(),
    }
}

/// The code of a callback request head, if it is the one callback this login expects.
pub fn parse_callback(head: &str, expected_state: &SecretValue) -> Result<SecretValue, AuthError> {
    let line = head.lines().next().unwrap_or_default();
    let mut words = line.split_whitespace();
    let (Some("GET"), Some(target)) = (words.next(), words.next()) else {
        return Err(AuthError::Callback("not a GET request".into()));
    };
    let url = Url::parse(&format!("http://127.0.0.1{target}"))
        .map_err(|_| AuthError::Callback("unreadable request target".into()))?;
    if url.path() != CALLBACK_PATH {
        return Err(AuthError::UnexpectedPath);
    }
    let (mut code, mut state, mut error) = (None, None, None);
    for (key, value) in url.query_pairs() {
        match key.as_ref() {
            "code" => code = Some(value.into_owned()),
            "state" => state = Some(value.into_owned()),
            "error" => error = Some(value.into_owned()),
            _ => {}
        }
    }
    // The state is compared in constant time (SecretValue equality).
    let state_ok = state
        .as_deref()
        .is_some_and(|s| SecretValue::new(s) == *expected_state);
    if !state_ok {
        return Err(AuthError::Callback("the state does not match".into()));
    }
    if error.is_some() {
        return Err(AuthError::Denied);
    }
    code.map(SecretValue::new)
        .ok_or_else(|| AuthError::Callback("no code in the callback".into()))
}

async fn read_head(socket: &mut tokio::net::TcpStream) -> Result<String, AuthError> {
    let mut head = Vec::new();
    let mut buffer = [0u8; 2048];
    while !head.windows(4).any(|w| w == b"\r\n\r\n") && head.len() < MAX_REQUEST_HEAD {
        let n = socket
            .read(&mut buffer)
            .await
            .map_err(|e| AuthError::Io(e.kind()))?;
        if n == 0 {
            break;
        }
        head.extend_from_slice(buffer.get(..n).unwrap_or_default());
    }
    Ok(String::from_utf8_lossy(&head).into_owned())
}

async fn respond(socket: &mut tokio::net::TcpStream, status: &str, text: &str) {
    let reply = format!(
        "HTTP/1.1 {status}\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
        text.len()
    );
    if socket.write_all(reply.as_bytes()).await.is_ok() {
        // The peer may already be gone; nothing else depends on the shutdown.
        if let Err(error) = socket.shutdown().await {
            eprintln!(
                "note: closing the callback connection failed: {}",
                error.kind()
            );
        }
    }
}

/// Waits for the one callback. A request to another path is answered 404 and ignored (a browser
/// asks for `/favicon.ico`); a wrong state ends the login. The listener closes on return.
async fn await_callback(
    listener: TcpListener,
    state: &SecretValue,
) -> Result<SecretValue, AuthError> {
    for _ in 0..MAX_CALLBACK_REQUESTS {
        let (mut socket, _) = listener
            .accept()
            .await
            .map_err(|e| AuthError::Io(e.kind()))?;
        let head = read_head(&mut socket).await?;
        match parse_callback(&head, state) {
            Ok(code) => {
                respond(
                    &mut socket,
                    "200 OK",
                    "Login finished. You can close this tab.",
                )
                .await;
                return Ok(code);
            }
            Err(AuthError::UnexpectedPath) => {
                respond(&mut socket, "404 Not Found", "not found").await;
            }
            Err(error) => {
                respond(&mut socket, "400 Bad Request", "login refused").await;
                return Err(error);
            }
        }
    }
    Err(AuthError::Callback("too many unexpected requests".into()))
}

/// The browser login: PKCE with a loopback redirect. `show` receives the authorization URL (the
/// caller opens the browser or prints it).
pub async fn login_loopback(
    client: &Client,
    base: &Url,
    discovery: &CliAuthDiscovery,
    show: &dyn Fn(&str),
) -> Result<StoredCredentials, AuthError> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| AuthError::Io(e.kind()))?;
    let port = listener
        .local_addr()
        .map_err(|e| AuthError::Io(e.kind()))?
        .port();
    let redirect_uri = format!("http://127.0.0.1:{port}{CALLBACK_PATH}");
    let client_id = register(client, &redirect_uri, false).await?;
    let verifier = Verifier::generate();
    let state = SecretValue::new(pkce::random_state());
    let mut authorize = Url::parse(&discovery.authorization_endpoint)
        .map_err(|_| AuthError::Contract("the authorization endpoint is not a url".into()))?;
    endpoint_path(base, authorize.as_str())?;
    authorize
        .query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", &client_id)
        .append_pair("redirect_uri", &redirect_uri)
        .append_pair("code_challenge", &pkce::challenge_s256(&verifier))
        .append_pair("code_challenge_method", "S256")
        .append_pair("scope", SCOPE)
        .append_pair("resource", &aggregate_resource(discovery))
        .append_pair("state", state.expose());
    show(authorize.as_str());
    let code = tokio::time::timeout(LOGIN_TIMEOUT, await_callback(listener, &state))
        .await
        .map_err(|_| AuthError::Timeout)??;
    let token_path = endpoint_path(base, &discovery.token_endpoint)?;
    let reply: TokenReply = client
        .post_form(
            &token_path,
            &[
                ("grant_type", "authorization_code"),
                ("code", code.expose()),
                ("redirect_uri", &redirect_uri),
                ("client_id", &client_id),
                ("code_verifier", verifier.as_str()),
                ("resource", &aggregate_resource(discovery)),
            ],
        )
        .await?;
    Ok(credentials(client_id, reply, None))
}

/// The device login (RFC 8628) for machines without a browser.
pub async fn login_device(
    client: &Client,
    base: &Url,
    discovery: &CliAuthDiscovery,
    show: &dyn Fn(&DeviceStart),
) -> Result<StoredCredentials, AuthError> {
    let client_id = register(client, "http://127.0.0.1/callback", true).await?;
    let start_path = endpoint_path(base, &discovery.device_authorization_endpoint)?;
    let token_path = endpoint_path(base, &discovery.token_endpoint)?;
    let start: DeviceStart = client
        .post_form(
            &start_path,
            &[
                ("client_id", &client_id),
                ("scope", SCOPE),
                ("resource", &aggregate_resource(discovery)),
            ],
        )
        .await?;
    show(&start);
    let mut interval = Duration::from_secs(start.interval.unwrap_or(5));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(start.expires_in);
    loop {
        tokio::time::sleep(interval).await;
        if tokio::time::Instant::now() >= deadline {
            return Err(AuthError::Expired);
        }
        let attempt: Result<TokenReply, ClientError> = client
            .post_form(
                &token_path,
                &[
                    ("grant_type", DEVICE_GRANT),
                    ("device_code", &start.device_code),
                    ("client_id", &client_id),
                ],
            )
            .await;
        match attempt {
            Ok(reply) => return Ok(credentials(client_id, reply, None)),
            Err(ClientError::Api(api)) => match device::next_step(&api.code, interval) {
                PollStep::Wait(next) => interval = next,
                PollStep::Expired => return Err(AuthError::Expired),
                PollStep::Denied => return Err(AuthError::Denied),
                PollStep::Fail => return Err(ClientError::Api(api).into()),
            },
            Err(other) => return Err(other.into()),
        }
    }
}

/// Whether the access token is past (or about to pass) its expiry.
pub fn is_expired(creds: &StoredCredentials, now: u64) -> bool {
    now + EXPIRY_SKEW_SECONDS >= creds.expires_at
}

/// Exchanges the refresh token. The rotated pair is saved before it is used; when saving fails
/// the new token is dropped, so the caller never runs on a token the disk does not know. A
/// refused refresh token (`invalid_grant`, which includes a reuse that revoked the family)
/// clears the local credentials.
pub async fn refresh(
    client: &Client,
    base: &Url,
    discovery: &CliAuthDiscovery,
    store: &dyn CredentialStore,
    profile: &str,
    creds: &StoredCredentials,
) -> Result<StoredCredentials, AuthError> {
    let Some(refresh_token) = &creds.refresh_token else {
        store.delete(profile)?;
        return Err(AuthError::NotLoggedIn);
    };
    let token_path = endpoint_path(base, &discovery.token_endpoint)?;
    let attempt: Result<TokenReply, ClientError> = client
        .post_form(
            &token_path,
            &[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token.expose()),
                ("client_id", &creds.client_id),
            ],
        )
        .await;
    match attempt {
        Ok(reply) => {
            let renewed = credentials(creds.client_id.clone(), reply, Some(creds.subject.clone()));
            store.save(profile, &renewed)?;
            Ok(renewed)
        }
        Err(ClientError::Api(api)) if api.code == "invalid_grant" => {
            store.delete(profile)?;
            Err(AuthError::NotLoggedIn)
        }
        Err(other) => Err(other.into()),
    }
}

/// Revokes a token at the gateway (RFC 7009).
pub async fn revoke(
    client: &Client,
    base: &Url,
    discovery: &CliAuthDiscovery,
    token: &SecretValue,
) -> Result<(), AuthError> {
    let path = endpoint_path(base, &discovery.revocation_endpoint)?;
    let _: serde_json::Value = client
        .post_form(&path, &[("token", token.expose())])
        .await
        .or_else(|error| match error {
            ClientError::Decode { .. } => Ok(serde_json::Value::Null),
            other => Err(other),
        })?;
    Ok(())
}
