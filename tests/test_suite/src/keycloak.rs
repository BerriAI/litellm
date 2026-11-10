//! Real Keycloak realms for the identity tests (plan D18): one realm per case, created and
//! deleted through the admin REST API of a Keycloak the user runs locally.
//!
//! Variables (see `ENVIRONMENT.md`): `LITELLM_TEST_KEYCLOAK_URL`,
//! `LITELLM_TEST_KEYCLOAK_ADMIN_USER`, `LITELLM_TEST_KEYCLOAK_ADMIN_PASSWORD`.

use std::collections::BTreeMap;
use std::time::Duration;

use bytes::Bytes;
use http::header::{AUTHORIZATION, CONTENT_TYPE, LOCATION};
use http::{HeaderMap, Method, Request, StatusCode};
use ipnet::IpNet;
use litellm_infra_http::{HttpClients, HttpConfig, OutboundClient, PoolKey, TlsProfile, UrlPolicy};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use crate::browser::exchange;
use crate::http_fixture::generate_identity;
use crate::live::require;
use crate::{SupportError, dist_dir, workspace_root};

const URL_VAR: &str = "LITELLM_TEST_KEYCLOAK_URL";
const USER_VAR: &str = "LITELLM_TEST_KEYCLOAK_ADMIN_USER";
const PASSWORD_VAR: &str = "LITELLM_TEST_KEYCLOAK_ADMIN_PASSWORD";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const POOL_PURPOSE: &str = "test-keycloak-admin";

/// Admin access to the local Keycloak.
#[derive(Clone)]
pub struct KeycloakAdmin {
    base: Url,
    user: String,
    password: SecretValue,
    http: OutboundClient,
    wstag: String,
    case: String,
}

/// A throwaway realm named `lgwtest-<wstag>-<case>`. Delete it with [`Realm::delete`] at the
/// end of the case; dropping it undeleted only logs the name left behind.
pub struct Realm {
    pub name: String,
    pub issuer: Url,
    admin: KeycloakAdmin,
    deleted: bool,
}

pub struct OidcClientSpec {
    pub client_id: String,
    pub redirect_uri: Url,
    pub confidential: bool,
    /// Whether the client demands PKCE (S256) on every authorization request.
    pub require_pkce: bool,
}

pub struct ClientCreds {
    pub client_id: String,
    pub secret: Option<SecretValue>,
}

pub struct SamlClientSpec {
    pub entity_id: String,
    pub acs_url: Url,
    pub sign_document: bool,
    pub sign_assertions: bool,
    /// `RSA_SHA256` or `RSA_SHA1`.
    pub signature_algorithm: &'static str,
    pub encrypt_assertions: bool,
}

pub struct SamlClient {
    pub idp_metadata_xml: String,
}

pub struct UserSpec {
    pub username: String,
    pub email: String,
    pub email_verified: bool,
    pub password: SecretValue,
    pub groups: Vec<String>,
    pub attributes: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserId(pub String);

impl KeycloakAdmin {
    /// `Some` when the Keycloak variables are set. Otherwise `local` mode records `case` in
    /// `skipped.tsv` and returns `None`, and `release`/`record` mode fails.
    pub fn connect(case: &str) -> Result<Option<KeycloakAdmin>, SupportError> {
        let Some(vars) = require(case, &[URL_VAR, USER_VAR, PASSWORD_VAR])? else {
            return Ok(None);
        };
        let var = |name: &'static str| {
            vars.get(name)
                .cloned()
                .ok_or(SupportError::MissingService(name))
        };
        let base = Url::parse(&var(URL_VAR)?)?;
        let origin = PoolKey::origin_of(&base)
            .ok_or_else(|| SupportError::Idp(format!("{URL_VAR} has no host or port")))?;
        let loopback = ["127.0.0.0/8", "::1/128"]
            .iter()
            .filter_map(|net| net.parse::<IpNet>().ok())
            .collect::<Vec<_>>();
        let http = HttpClients::new(HttpConfig {
            request_timeout: REQUEST_TIMEOUT,
            ..HttpConfig::default()
        })?
        .client(
            PoolKey {
                purpose: POOL_PURPOSE.to_owned(),
                origin,
                tls: TlsProfile::Default,
                credential: None,
            },
            UrlPolicy::with_allowed(loopback),
        )?;
        Ok(Some(KeycloakAdmin {
            base,
            user: var(USER_VAR)?,
            password: SecretValue::new(var(PASSWORD_VAR)?),
            http,
            wstag: xtask::db::workspace_tag(&workspace_root())?,
            case: case.to_owned(),
        }))
    }

    /// Creates the case's realm. User attributes are enabled so `UserSpec::attributes` survive
    /// Keycloak's declarative user profile.
    pub async fn create_realm(&self) -> Result<Realm, SupportError> {
        let name = self.realm_name();
        self.call(
            Method::POST,
            "admin/realms",
            Some(json!({
                "realm": name,
                "enabled": true,
                "sslRequired": "none",
                "registrationAllowed": false,
                "loginWithEmailAllowed": true,
                "duplicateEmailsAllowed": false,
                "verifyEmail": false,
            })),
            &[StatusCode::CREATED],
        )
        .await?;
        let realm = Realm {
            issuer: self.base.join(&format!("realms/{name}"))?,
            name,
            admin: self.clone(),
            deleted: false,
        };
        realm.enable_unmanaged_attributes().await?;
        Ok(realm)
    }

    fn realm_name(&self) -> String {
        let case = self
            .case
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect::<String>();
        format!("lgwtest-{}-{case}", self.wstag)
    }

    async fn admin_token(&self) -> Result<SecretValue, SupportError> {
        let url = self
            .base
            .join("realms/master/protocol/openid-connect/token")?;
        let fields = [
            ("grant_type", "password"),
            ("client_id", "admin-cli"),
            ("username", self.user.as_str()),
            ("password", self.password.expose()),
        ];
        let (status, _, body) = self.send_form(&url, &fields, None).await?;
        if status != StatusCode::OK {
            return Err(SupportError::Idp(format!(
                "admin token request answered {status}"
            )));
        }
        access_token(&body)
    }

    async fn send_form(
        &self,
        url: &Url,
        fields: &[(&str, &str)],
        bearer: Option<&SecretValue>,
    ) -> Result<(StatusCode, HeaderMap, Bytes), SupportError> {
        let body = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(fields)
            .finish();
        let mut builder = Request::builder()
            .method(Method::POST)
            .uri(url.as_str())
            .header(CONTENT_TYPE, "application/x-www-form-urlencoded");
        if let Some(token) = bearer {
            builder = builder.header(AUTHORIZATION, format!("Bearer {}", token.expose()));
        }
        let request = builder
            .body(Bytes::from(body))
            .map_err(|e| SupportError::Idp(format!("request build failed: {e}")))?;
        exchange(&self.http, request).await
    }

    /// An admin REST call under `<base>/<path>`; the status must be one of `ok`.
    async fn call(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
        ok: &[StatusCode],
    ) -> Result<(HeaderMap, Bytes), SupportError> {
        let token = self.admin_token().await?;
        let url = self.base.join(path)?;
        let mut builder = Request::builder()
            .method(method.clone())
            .uri(url.as_str())
            .header(AUTHORIZATION, format!("Bearer {}", token.expose()));
        let payload = match body {
            Some(value) => {
                builder = builder.header(CONTENT_TYPE, "application/json");
                Bytes::from(value.to_string())
            }
            None => Bytes::new(),
        };
        let request = builder
            .body(payload)
            .map_err(|e| SupportError::Idp(format!("request build failed: {e}")))?;
        let (status, headers, body) = exchange(&self.http, request).await?;
        if ok.contains(&status) {
            return Ok((headers, body));
        }
        let detail = serde_json::from_slice::<Value>(&body)
            .ok()
            .and_then(|v| {
                v.get("errorMessage")
                    .or_else(|| v.get("error"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_default();
        Err(SupportError::Idp(format!(
            "{method} {path} answered {status}: {detail}"
        )))
    }

    async fn call_json(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value, SupportError> {
        let (_, bytes) = self.call(method, path, body, &[StatusCode::OK]).await?;
        Ok(serde_json::from_slice(&bytes)?)
    }
}

impl Realm {
    /// Deletes the realm; call it at the end of every case.
    pub async fn delete(mut self) -> Result<(), SupportError> {
        self.admin
            .call(
                Method::DELETE,
                &format!("admin/realms/{}", self.name),
                None,
                &[StatusCode::NO_CONTENT],
            )
            .await?;
        self.deleted = true;
        Ok(())
    }

    /// Sets the lifespan of the realm's access tokens.
    pub async fn set_access_token_lifespan(&self, lifespan: Duration) -> Result<(), SupportError> {
        self.admin
            .call(
                Method::PUT,
                &format!("admin/realms/{}", self.name),
                Some(json!({ "accessTokenLifespan": lifespan.as_secs() })),
                &[StatusCode::NO_CONTENT],
            )
            .await
            .map(drop)
    }

    pub async fn oidc_client(&self, spec: OidcClientSpec) -> Result<ClientCreds, SupportError> {
        let uuid = self
            .create(
                "clients",
                json!({
                    "clientId": spec.client_id,
                    "protocol": "openid-connect",
                    "enabled": true,
                    "publicClient": !spec.confidential,
                    "standardFlowEnabled": true,
                    "directAccessGrantsEnabled": false,
                    "serviceAccountsEnabled": spec.confidential,
                    "redirectUris": [spec.redirect_uri.as_str()],
                    "attributes": if spec.require_pkce { json!({"pkce.code.challenge.method": "S256"}) } else { json!({}) },
                }),
            )
            .await?;
        let secret = if spec.confidential {
            let value = self
                .admin
                .call_json(
                    Method::GET,
                    &format!("admin/realms/{}/clients/{uuid}/client-secret", self.name),
                    None,
                )
                .await?;
            let secret = value
                .get("value")
                .and_then(Value::as_str)
                .ok_or_else(|| SupportError::Idp("client secret missing".to_owned()))?;
            Some(SecretValue::new(secret))
        } else {
            None
        };
        Ok(ClientCreds {
            client_id: spec.client_id,
            secret,
        })
    }

    pub async fn saml_client(&self, spec: SamlClientSpec) -> Result<SamlClient, SupportError> {
        let certificate = if spec.encrypt_assertions {
            Some(self.encryption_certificate()?)
        } else {
            None
        };
        let mut attributes = json!({
            "saml_name_id_format": "email",
            "saml.authnstatement": "true",
            "saml.force.post.binding": "true",
            "saml.client.signature": "false",
            "saml.server.signature": spec.sign_document.to_string(),
            "saml.assertion.signature": spec.sign_assertions.to_string(),
            "saml.signature.algorithm": spec.signature_algorithm,
            "saml.encrypt": spec.encrypt_assertions.to_string(),
            "saml_assertion_consumer_url_post": spec.acs_url.as_str(),
        });
        if let (Some(map), Some(certificate)) = (attributes.as_object_mut(), certificate) {
            map.insert("saml.encryption.certificate".to_owned(), json!(certificate));
        }
        self.create(
            "clients",
            json!({
                "clientId": spec.entity_id,
                "protocol": "saml",
                "enabled": true,
                "redirectUris": [spec.acs_url.as_str()],
                "attributes": attributes,
            }),
        )
        .await?;
        let descriptor = self
            .admin
            .base
            .join(&format!("realms/{}/protocol/saml/descriptor", self.name))?;
        let request = Request::builder()
            .method(Method::GET)
            .uri(descriptor.as_str())
            .body(Bytes::new())
            .map_err(|e| SupportError::Idp(format!("request build failed: {e}")))?;
        let (status, _, body) = exchange(&self.admin.http, request).await?;
        if status != StatusCode::OK {
            return Err(SupportError::Idp(format!(
                "saml descriptor answered {status}"
            )));
        }
        Ok(SamlClient {
            idp_metadata_xml: String::from_utf8_lossy(&body).into_owned(),
        })
    }

    pub async fn user(&self, spec: UserSpec) -> Result<UserId, SupportError> {
        let id = self
            .create(
                "users",
                json!({
                    "username": spec.username,
                    "email": spec.email,
                    "emailVerified": spec.email_verified,
                    "enabled": true,
                    "firstName": "Test",
                    "lastName": "User",
                    "attributes": spec.attributes,
                }),
            )
            .await?;
        self.admin
            .call(
                Method::PUT,
                &format!("admin/realms/{}/users/{id}/reset-password", self.name),
                Some(json!({
                    "type": "password",
                    "value": spec.password.expose(),
                    "temporary": false,
                })),
                &[StatusCode::NO_CONTENT],
            )
            .await?;
        for group in &spec.groups {
            let group_id = self.group_id(group).await?;
            self.admin
                .call(
                    Method::PUT,
                    &format!("admin/realms/{}/users/{id}/groups/{group_id}", self.name),
                    None,
                    &[StatusCode::NO_CONTENT],
                )
                .await?;
        }
        Ok(UserId(id))
    }

    /// Adds a mapper putting the constant `value` into the `claim` of the client's tokens.
    pub async fn hardcoded_claim(
        &self,
        client_id: &str,
        claim: &str,
        value: &str,
    ) -> Result<(), SupportError> {
        self.mapper(
            client_id,
            json!({
                "name": format!("hardcoded-{claim}"),
                "protocol": "openid-connect",
                "protocolMapper": "oidc-hardcoded-claim-mapper",
                "config": {
                    "claim.name": claim,
                    "claim.value": value,
                    "jsonType.label": "String",
                    "id.token.claim": "true",
                    "access.token.claim": "true",
                    "userinfo.token.claim": "true",
                },
            }),
        )
        .await
    }

    /// Adds a mapper putting the user's group names into the `groups` claim.
    pub async fn groups_claim(&self, client_id: &str) -> Result<(), SupportError> {
        self.mapper(
            client_id,
            json!({
                "name": "groups",
                "protocol": "openid-connect",
                "protocolMapper": "oidc-group-membership-mapper",
                "config": {
                    "claim.name": "groups",
                    "full.path": "false",
                    "id.token.claim": "true",
                    "access.token.claim": "true",
                    "userinfo.token.claim": "true",
                },
            }),
        )
        .await
    }

    /// An access token of the confidential client's service account (`client_credentials`).
    pub async fn service_account_token(
        &self,
        client: &ClientCreds,
    ) -> Result<SecretValue, SupportError> {
        let secret = client
            .secret
            .as_ref()
            .ok_or_else(|| SupportError::Idp("client has no secret".to_owned()))?;
        let url = self.admin.base.join(&format!(
            "realms/{}/protocol/openid-connect/token",
            self.name
        ))?;
        let fields = [
            ("grant_type", "client_credentials"),
            ("client_id", client.client_id.as_str()),
            ("client_secret", secret.expose()),
        ];
        let (status, _, body) = self.admin.send_form(&url, &fields, None).await?;
        if status != StatusCode::OK {
            return Err(SupportError::Idp(format!(
                "service account token request answered {status}"
            )));
        }
        access_token(&body)
    }

    /// POSTs `body` to `admin/realms/<name>/<collection>` and returns the new id taken from
    /// the `Location` header.
    async fn create(&self, collection: &str, body: Value) -> Result<String, SupportError> {
        let (headers, _) = self
            .admin
            .call(
                Method::POST,
                &format!("admin/realms/{}/{collection}", self.name),
                Some(body),
                &[StatusCode::CREATED],
            )
            .await?;
        headers
            .get(LOCATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|location| location.rsplit('/').next())
            .map(str::to_owned)
            .ok_or_else(|| SupportError::Idp(format!("{collection}: no Location header")))
    }

    async fn client_uuid(&self, client_id: &str) -> Result<String, SupportError> {
        let query = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("clientId", client_id)
            .finish();
        let found = self
            .admin
            .call_json(
                Method::GET,
                &format!("admin/realms/{}/clients?{query}", self.name),
                None,
            )
            .await?;
        found
            .get(0)
            .and_then(|c| c.get("id"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| SupportError::Idp(format!("no client `{client_id}`")))
    }

    async fn mapper(&self, client_id: &str, mapper: Value) -> Result<(), SupportError> {
        let uuid = self.client_uuid(client_id).await?;
        self.create(&format!("clients/{uuid}/protocol-mappers/models"), mapper)
            .await?;
        Ok(())
    }

    /// The id of group `name`, created on first use.
    async fn group_id(&self, name: &str) -> Result<String, SupportError> {
        let query = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("search", name)
            .append_pair("exact", "true")
            .finish();
        let found = self
            .admin
            .call_json(
                Method::GET,
                &format!("admin/realms/{}/groups?{query}", self.name),
                None,
            )
            .await?;
        let existing = found
            .as_array()
            .into_iter()
            .flatten()
            .find(|g| g.get("name").and_then(Value::as_str) == Some(name))
            .and_then(|g| g.get("id").and_then(Value::as_str))
            .map(str::to_owned);
        match existing {
            Some(id) => Ok(id),
            None => self.create("groups", json!({ "name": name })).await,
        }
    }

    async fn enable_unmanaged_attributes(&self) -> Result<(), SupportError> {
        let path = format!("admin/realms/{}/users/profile", self.name);
        let mut profile = self.admin.call_json(Method::GET, &path, None).await?;
        let Some(fields) = profile.as_object_mut() else {
            return Err(SupportError::Idp(
                "user profile is not an object".to_owned(),
            ));
        };
        fields.insert("unmanagedAttributePolicy".to_owned(), json!("ENABLED"));
        self.admin
            .call(Method::PUT, &path, Some(profile), &[StatusCode::OK])
            .await?;
        Ok(())
    }

    /// Base64 DER of a fresh self-signed certificate, the form Keycloak stores in
    /// `saml.encryption.certificate`.
    fn encryption_certificate(&self) -> Result<String, SupportError> {
        let dir = dist_dir(&format!("keycloak_{}", self.name))?;
        let (pem, _) = generate_identity(&dir, "saml-encryption")?;
        let text = String::from_utf8_lossy(&pem);
        Ok(text
            .lines()
            .filter(|line| !line.starts_with("-----"))
            .collect::<String>())
    }
}

impl Drop for Realm {
    fn drop(&mut self) {
        if !self.deleted {
            tracing::warn!(realm = %self.name, "keycloak realm was not deleted and is left behind");
        }
    }
}

fn access_token(body: &[u8]) -> Result<SecretValue, SupportError> {
    let value: Value = serde_json::from_slice(body)?;
    value
        .get("access_token")
        .and_then(Value::as_str)
        .map(SecretValue::new)
        .ok_or_else(|| SupportError::Idp("token response has no access_token".to_owned()))
}
