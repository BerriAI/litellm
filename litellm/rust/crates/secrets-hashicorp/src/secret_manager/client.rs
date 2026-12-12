use super::*;

impl HashicorpVault {
    pub(super) async fn client_for_location(
        &self,
        location: &SecretLocation,
    ) -> Result<Arc<VaultClient>, Error> {
        let client = self.vault_client().await?;
        if client.settings.namespace == location.namespace {
            return Ok(client);
        }
        self.build_client(location.namespace.as_deref(), &client.settings.token)
            .map(Arc::new)
    }

    pub(super) async fn vault_client(&self) -> Result<Arc<VaultClient>, Error> {
        let held: CachedClient = self.auth_client.get(&(), &|| self.login()).await?;
        Ok(held.client)
    }

    async fn login(&self) -> Result<CachedClient, Error> {
        let (client, expires_at): (VaultClient, Option<SystemTime>) =
            match (self.config.approle.as_ref(), self.config.tls_cert.as_ref()) {
                (Some(approle), _) => {
                    let login_client: VaultClient =
                        self.build_client(self.config.login_namespace(), "")?;
                    let auth = approle::login(
                        &login_client,
                        &approle.mount_path,
                        &approle.role_id,
                        approle.secret_id.expose(),
                    )
                    .await
                    .map_err(|error| map_api_error(error, ErrorContext::Login))?;
                    (
                        self.build_client(self.config.secret_namespace(), &auth.client_token)?,
                        self.token_expiry(auth.lease_duration),
                    )
                }
                (None, Some(tls)) => {
                    let login_client: VaultClient =
                        self.build_client(self.config.login_namespace(), "")?;
                    let endpoint: CertLoginRequest = CertLoginRequest::new(tls.role.as_deref());
                    let auth = api::auth(&login_client, endpoint)
                        .await
                        .map_err(|error| map_api_error(error, ErrorContext::Login))?;
                    (
                        self.build_client(self.config.secret_namespace(), &auth.client_token)?,
                        self.token_expiry(auth.lease_duration),
                    )
                }
                (None, None) => {
                    let token: SecretValue =
                        self.config.token.clone().ok_or(Error::NoAuthConfigured)?;
                    (
                        self.build_client(self.config.secret_namespace(), token.expose())?,
                        None,
                    )
                }
            };
        Ok(CachedClient {
            client: Arc::new(client),
            expires_at,
        })
    }

    fn token_expiry(&self, lease_duration: u64) -> Option<SystemTime> {
        (lease_duration > 0).then(|| self.auth_client.now() + Duration::from_secs(lease_duration))
    }

    pub(super) fn build_client(
        &self,
        namespace: Option<&str>,
        token: &str,
    ) -> Result<VaultClient, Error> {
        let settings = VaultClientSettingsBuilder::default()
            .address(&self.config.address)
            .token(token.to_owned())
            .namespace(namespace.map(str::to_owned))
            .identity(identity_for(self.config.tls_cert.as_ref())?)
            .ca_certs(Vec::new())
            .verify(true)
            .build()
            .map_err(Error::ClientSettings)?;
        VaultClient::new(settings).map_err(Error::from)
    }
}

fn identity_for(tls: Option<&TlsCertAuth>) -> Result<Option<Identity>, Error> {
    tls.map(|tls| {
        let cert: Vec<u8> = std::fs::read(&tls.cert_path).map_err(|source| Error::TlsIdentity {
            path: tls.cert_path.clone(),
            source: litellm_error::Source::new(source),
        })?;
        let key: Vec<u8> = std::fs::read(&tls.key_path).map_err(|source| Error::TlsIdentity {
            path: tls.key_path.clone(),
            source: litellm_error::Source::new(source),
        })?;
        Identity::from_pem(&[cert.as_slice(), key.as_slice()].concat()).map_err(|source| {
            Error::TlsIdentity {
                path: tls.cert_path.clone(),
                source: litellm_error::Source::new(source),
            }
        })
    })
    .transpose()
}

#[cfg(test)]
mod tests {
    use litellm_credential_refresh::Clock;
    use litellm_credential_refresh_testing::{Case, Refused, Reply, Script, Subject, check};
    use rstest::rstest;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };

    use super::*;
    use crate::AppRoleAuth;

    struct Login(HashicorpVault);

    impl Subject for Login {
        async fn get(&self) -> Result<u32, Refused> {
            match self.0.vault_client().await {
                Ok(client) => Ok(client.settings.token.parse().unwrap()),
                Err(Error::ExpiredLogin) => Err(Refused::Expired),
                Err(_) => Err(Refused::Source),
            }
        }
    }

    fn login_answer(script: &Script, clock: &Clock) -> ResponseTemplate {
        let Reply::Granted { serial, expires_at } = script.pop() else {
            return ResponseTemplate::new(503);
        };
        let lease_duration = expires_at.map_or(0, |expires_at| {
            expires_at.duration_since(clock()).unwrap().as_secs()
        });
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "auth": {
                "client_token": serial.to_string(),
                "accessor": "",
                "policies": [],
                "token_policies": [],
                "metadata": null,
                "lease_duration": lease_duration,
                "renewable": false,
                "entity_id": "",
                "token_type": "service",
                "orphan": false
            },
            "lease_id": "",
            "lease_duration": lease_duration,
            "renewable": false,
            "request_id": "",
            "warnings": null,
            "wrap_info": null
        }))
    }

    /// Vault grants a lease as a length of time, so it cannot answer a login that has already
    /// expired, and [`LOGIN`] never calls a token stale. The cases about either do not apply.
    #[rstest]
    #[tokio::test]
    async fn an_approle_login_keeps_the_shared_refresh_rules(
        #[values(
            Case::Fresh,
            Case::ExpiredFreshFetch,
            Case::ExpiredFailedFetch,
            Case::Undated,
            Case::ConcurrentCold
        )]
        case: Case,
    ) {
        let server = MockServer::start().await;
        let address = server.uri();
        let scripted = Arc::new(std::sync::OnceLock::<(Script, Clock)>::new());
        let answering = scripted.clone();
        Mock::given(method("POST"))
            .and(path("/v1/auth/approle/login"))
            .respond_with(move |_: &wiremock::Request| {
                let (script, clock) = answering.get().unwrap();
                login_answer(script, clock)
            })
            .mount(&server)
            .await;

        check(case, LOGIN, |script, clock| {
            scripted.set((script, clock.clone())).ok();
            let environment = move |name: &str| (name == "HCP_VAULT_ADDR").then(|| address.clone());
            let config = HashicorpVaultConfig {
                approle: Some(AppRoleAuth {
                    role_id: "role".to_owned(),
                    secret_id: SecretValue::new("secret"),
                    mount_path: "approle".to_owned(),
                }),
                ..HashicorpVaultConfig::from_environment(&environment).unwrap()
            };
            let vault = HashicorpVault::from_config(config, true).unwrap();
            Login(HashicorpVault {
                auth_client: vault.auth_client.clone().with_clock(clock),
                ..vault
            })
        })
        .await;
    }
}
