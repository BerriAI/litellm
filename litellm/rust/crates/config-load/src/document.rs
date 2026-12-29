//! The config file as one document, with the config the proxy stores in its database layered in
//! the way `ProxyConfig.get_config` and `add_deployment` leave the Python proxy's config. The
//! stored settings rows go under the file before its `os.environ/` references are read. The stored
//! models go in after, each reading a reference only where `_resolve_db_litellm_param` does, so
//! `os.environ/` text a stored row holds anywhere else stays text.

use std::{path::Path, sync::Arc};

use litellm_config::{
    Config, Value,
    db::{
        models::{self, DbCredential, DbModel, MissingCredential},
        settings::{self, SettingsRows, Shadowed},
        switches::SupportedDbObjects,
    },
};
use litellm_env::Lookup;
use litellm_secrets::SecretResolver;

use crate::{ConfigEnvironment, Error, environ, environment_values, includes};

/// The config file with every file its `include` names merged in, its `os.environ/` references
/// not read yet. It holds whatever the file holds in plain text, so it has no `Debug`.
#[derive(Clone)]
pub struct Document(Value);

impl Document {
    pub fn read(path: &Path) -> Result<Self, Error> {
        includes::load(path).map(Self)
    }

    /// The typed config, with every `os.environ/` reference read through `secrets` and the
    /// config's `environment_variables` in front of the environment `secrets` reads. That same
    /// environment is put under the config, so a key the config leaves unset is read from its
    /// variable. Each model's named credential is filled in from the file's `credential_list`.
    pub async fn resolve(self, secrets: SecretResolver) -> Result<Config, Error> {
        let (config, missing) = self.resolve_with_stored(secrets, [], []).await?;
        for MissingCredential {
            model_name,
            credential_name,
        } in missing
        {
            tracing::warn!(
                model_name,
                credential_name,
                "a model names a credential the config does not hold, so python answers the model"
            );
        }
        Ok(config)
    }

    /// [`Self::resolve`] with `models` added to the model list and every model's named credential
    /// filled in, and the credential names neither source holds. A stored model reads only its
    /// top-level `litellm_params` references, and a stored credential the top-level references in
    /// its values, through the same layered environment as the file.
    pub async fn resolve_with_stored(
        self,
        secrets: SecretResolver,
        models: impl IntoIterator<Item = DbModel>,
        credentials: impl IntoIterator<Item = DbCredential>,
    ) -> Result<(Config, Box<[MissingCredential]>), Error> {
        let process = secrets.environment();
        let (document, layered) = environ::resolve(self.0, secrets).await?;
        let layered = &layered;
        let mut resolved = Vec::new();
        for model in models {
            resolved.push(
                model
                    .resolve(|reference| async move { environ::read(&reference, layered).await })
                    .await?,
            );
        }
        let mut resolved_credentials = Vec::new();
        for credential in credentials {
            let name = credential.credential_name.clone();
            let name = name.as_str();
            resolved_credentials.push(
                credential
                    .resolve(|reference| async move {
                        read_credential_reference(name, &reference, layered).await
                    })
                    .await,
            );
        }
        let merged = models::merge(document, resolved, resolved_credentials)?;
        for withheld in &merged.withheld_secrets {
            tracing::warn!(
                model_name = withheld.model_name,
                credential_name = withheld.credential_name,
                "a model calls a host its credential's oidc/ api_key is not bound to, so the key is left out and python answers the model"
            );
        }
        let missing = merged.missing_credentials.clone();
        Ok((with_environments(merged.into_config()?, process)?, missing))
    }

    /// The document with the stored settings rows under it, and the stored keys the file
    /// shadows.
    pub fn overlay(self, rows: &SettingsRows) -> (Self, Box<[Shadowed]>) {
        let overlaid = settings::overlay(self.0, rows);
        (Self(overlaid.document), overlaid.shadowed)
    }

    /// The keys of `section` and the value each holds, which after [`Self::overlay`] is the
    /// stored value when the file leaves the key unset.
    pub fn section(&self, section: &str) -> impl Iterator<Item = (&str, &Value)> {
        self.0
            .get(section)
            .and_then(Value::as_mapping)
            .into_iter()
            .flatten()
            .filter_map(|(key, value)| Some((key.as_str()?, value)))
    }

    /// `general_settings.supported_db_objects` as the document sets it, which after
    /// [`Self::overlay`] is the stored value when the file leaves it unset.
    pub fn supported_db_objects(&self) -> SupportedDbObjects {
        SupportedDbObjects::from_yaml_value(
            self.0
                .get("general_settings")
                .and_then(|general| general.get("supported_db_objects")),
        )
    }
}

/// The text a stored credential's `reference` stands for. One unreadable reference must not stop
/// the config from loading, so it is `None`, with a warning.
async fn read_credential_reference(
    credential_name: &str,
    reference: &str,
    secrets: &SecretResolver,
) -> Option<String> {
    let text = match environ::read(reference, secrets).await {
        Ok(Value::String(text)) if !text.is_empty() => Some(text),
        Ok(_) | Err(_) => None,
    };
    if text.is_none() {
        tracing::warn!(
            credential_name,
            reference,
            "a stored credential's reference has no value, so it stays as written"
        );
    }
    text
}

/// `config` with its `environment_variables` in front of `process` under it, so a key the config
/// leaves unset is read from its variable, and `process` alone under the keys the proxy reads
/// before it exports `environment_variables`.
fn with_environments(
    config: Config,
    process: Arc<dyn Lookup + Send + Sync>,
) -> Result<Config, Error> {
    let environment = ConfigEnvironment::new(
        environment_values(&config.environment_variables)?,
        Arc::clone(&process),
    );
    Ok(config
        .with_environment(&environment)
        .with_process_environment(process.as_ref()))
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use litellm_config::{Object, Spelled, db::switches::DbObject};
    use litellm_secret_value::SecretValue;
    use litellm_secrets::{OidcResolver, SecretManagerState};
    use rstest::{fixture, rstest};

    use super::*;

    #[fixture]
    fn secrets() -> SecretResolver {
        SecretResolver::new_python_compatible(
            Arc::new(SecretManagerState::default()),
            Arc::new(|name: &str| (name == "PROCESS_KEY").then(|| "from-process".to_owned())),
            OidcResolver::new(litellm_http::Client::for_test()),
        )
    }

    fn document(yaml: &str) -> Document {
        Document(litellm_yaml::from_str(yaml).unwrap())
    }

    fn object(yaml: &str) -> Object {
        serde_yaml_ng::from_str(yaml).unwrap()
    }

    fn stored_model(params: &str) -> DbModel {
        DbModel {
            model_id: "stored-id".into(),
            model_name: "stored".into(),
            litellm_params: object(params),
            model_info: Object::default(),
            blocked: false,
        }
    }

    #[rstest]
    #[case::from_the_stored_variables("api_key: os.environ/STORED_KEY", "from-row")]
    #[case::from_the_process("api_key: os.environ/PROCESS_KEY", "from-process")]
    #[case::from_a_stored_credential("litellm_credential_name: stored-credential", "credential")]
    #[tokio::test]
    async fn a_stored_model_reads_its_references_after_the_stored_variables_are_layered_in(
        secrets: SecretResolver,
        #[case] params: &str,
        #[case] api_key: &str,
    ) {
        let rows = SettingsRows {
            environment_variables: BTreeMap::from([(
                "STORED_KEY".to_owned(),
                SecretValue::new("from-row".to_owned()),
            )]),
            ..SettingsRows::default()
        };
        let credential = DbCredential {
            credential_name: "stored-credential".into(),
            credential_values: object("api_key: credential"),
        };
        let (overlaid, _) = document("model_list: []\n").overlay(&rows);

        let (config, missing) = overlaid
            .resolve_with_stored(
                secrets,
                [stored_model(&format!("model: anthropic/claude\n{params}"))],
                [credential],
            )
            .await
            .unwrap();

        assert!(missing.is_empty());
        let key = config.model_list[0]
            .litellm_params
            .api_key
            .as_ref()
            .unwrap();
        assert_eq!(key.expose(), api_key);
    }

    #[rstest]
    #[case::from_the_process("os.environ/PROCESS_KEY", "from-process")]
    #[case::from_the_stored_variables("os.environ/STORED_KEY", "from-row")]
    #[case::unset("os.environ/LOST_KEY", "os.environ/LOST_KEY")]
    #[case::empty("os.environ/EMPTY_KEY", "os.environ/EMPTY_KEY")]
    #[tokio::test]
    async fn a_stored_credential_reads_its_references(
        secrets: SecretResolver,
        #[case] written: &str,
        #[case] api_key: &str,
    ) {
        let variable =
            |name: &str, value: &str| (name.to_owned(), SecretValue::new(value.to_owned()));
        let rows = SettingsRows {
            environment_variables: BTreeMap::from([
                variable("STORED_KEY", "from-row"),
                variable("EMPTY_KEY", ""),
            ]),
            ..SettingsRows::default()
        };
        let credential = DbCredential {
            credential_name: "shared".into(),
            credential_values: object(&format!(
                "{{api_key: {written}, nested: {{key: os.environ/PROCESS_KEY}}}}"
            )),
        };
        let (overlaid, _) = document("model_list: []\n").overlay(&rows);

        let (config, _) = overlaid
            .resolve_with_stored(
                secrets,
                [stored_model(
                    "{model: anthropic/claude, litellm_credential_name: shared}",
                )],
                [credential],
            )
            .await
            .unwrap();

        let params = &config.model_list[0].litellm_params;
        assert_eq!(params.api_key.as_ref().unwrap().expose(), api_key);
        assert_eq!(
            params.extra["nested"].to_string(),
            r#"{"key":"os.environ/PROCESS_KEY"}"#
        );
    }

    #[rstest]
    #[case::filled("shared", Some("from-process"), &[])]
    #[case::named_by_nobody("lost", None, &[("claude", "lost")])]
    #[tokio::test]
    async fn the_files_own_credential_list_fills_in_a_model_or_names_it(
        secrets: SecretResolver,
        #[case] credential_name: &str,
        #[case] api_key: Option<&str>,
        #[case] unfilled: &[(&str, &str)],
    ) {
        let config = document(&format!(
            "credential_list:\n  - credential_name: shared\n    credential_values: {{api_key: os.environ/PROCESS_KEY}}\n\
             model_list:\n  - model_name: claude\n    litellm_params: {{model: anthropic/claude, litellm_credential_name: {credential_name}}}\n"
        ))
        .resolve(secrets)
        .await
        .unwrap();

        let key = config.model_list[0].litellm_params.api_key.as_ref();
        assert_eq!(key.map(SecretValue::expose), api_key);
        assert_eq!(
            config
                .unfilled_credentials
                .iter()
                .map(|unfilled| (&*unfilled.model_name, &*unfilled.credential_name))
                .collect::<Vec<_>>(),
            unfilled
        );
    }

    #[rstest]
    #[case::only_a_stored_variable_sets_it(None, None)]
    #[case::the_process_sets_it_too(Some("5"), Some(5.0))]
    #[tokio::test]
    async fn a_stored_config_reads_request_timeout_from_the_process_and_never_from_a_stored_variable(
        #[case] process: Option<&'static str>,
        #[case] seconds: Option<f64>,
    ) {
        let secrets = SecretResolver::new_python_compatible(
            Arc::new(SecretManagerState::default()),
            Arc::new(move |name: &str| {
                (name == "REQUEST_TIMEOUT")
                    .then_some(process)
                    .flatten()
                    .map(str::to_owned)
            }),
            OidcResolver::new(litellm_http::Client::for_test()),
        );
        let rows = SettingsRows {
            environment_variables: BTreeMap::from([(
                "REQUEST_TIMEOUT".to_owned(),
                SecretValue::new("2".to_owned()),
            )]),
            ..SettingsRows::default()
        };
        let (overlaid, _) = document("model_list: []\n").overlay(&rows);

        let (config, _) = overlaid.resolve_with_stored(secrets, [], []).await.unwrap();

        assert_eq!(
            config.litellm_settings.request_timeout,
            seconds.map(Spelled::Value)
        );
    }

    #[rstest]
    #[case::a_stored_file_leaves_it_unset("file:///etc/prices.json", None, None)]
    #[case::a_stored_file_leaves_the_process_one(
        "file:///etc/prices.json",
        Some("file:///srv/prices.json"),
        Some("file:///srv/prices.json")
    )]
    #[case::a_stored_https_url_sets_it(
        "https://prices.example.com/cost.json",
        None,
        Some("https://prices.example.com/cost.json")
    )]
    #[tokio::test]
    async fn a_stored_config_reads_a_file_cost_map_url_only_from_the_process(
        #[case] stored: &'static str,
        #[case] process: Option<&'static str>,
        #[case] url: Option<&'static str>,
    ) {
        let secrets = SecretResolver::new_python_compatible(
            Arc::new(SecretManagerState::default()),
            Arc::new(move |name: &str| {
                (name == "LITELLM_MODEL_COST_MAP_URL")
                    .then_some(process)
                    .flatten()
                    .map(str::to_owned)
            }),
            OidcResolver::new(litellm_http::Client::for_test()),
        );
        let rows = SettingsRows {
            environment_variables: BTreeMap::from([(
                "LITELLM_MODEL_COST_MAP_URL".to_owned(),
                SecretValue::new(stored.to_owned()),
            )]),
            ..SettingsRows::default()
        };
        let (overlaid, _) = document("model_list: []\n").overlay(&rows);

        let (config, _) = overlaid.resolve_with_stored(secrets, [], []).await.unwrap();

        assert_eq!(
            config
                .litellm_settings
                .model_cost_map_url
                .as_ref()
                .map(SecretValue::expose),
            url
        );
    }

    #[rstest]
    fn a_section_lists_the_files_keys_with_the_stored_ones_it_leaves_unset() {
        let rows = SettingsRows {
            router_settings: object("redis_host: stored\nnum_retries: 3"),
            ..SettingsRows::default()
        };
        let (overlaid, _) = document("router_settings:\n  num_retries: 1\n").overlay(&rows);

        let section: BTreeMap<&str, &Value> = overlaid.section("router_settings").collect();

        assert_eq!(
            section,
            BTreeMap::from([
                ("num_retries", &Value::from(1)),
                ("redis_host", &Value::from("stored")),
            ])
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_stored_model_reads_the_environment_only_in_its_top_level_params(
        secrets: SecretResolver,
    ) {
        let model = DbModel {
            model_name: "os.environ/PROCESS_KEY".into(),
            model_info: object("team_public_model_name: os.environ/PROCESS_KEY"),
            ..stored_model(
                "{model: anthropic/claude, api_key: os.environ/PROCESS_KEY, litellm_metadata: {nested: os.environ/PROCESS_KEY}}",
            )
        };

        let (config, _) = document("model_list: []\n")
            .resolve_with_stored(secrets, [model], [])
            .await
            .unwrap();

        let model = &config.model_list[0];
        assert_eq!(model.model_name, "os.environ/PROCESS_KEY");
        assert_eq!(
            model.model_info.get("team_public_model_name"),
            Some(&Value::from("os.environ/PROCESS_KEY"))
        );
        assert_eq!(
            model
                .litellm_params
                .api_key
                .as_ref()
                .map(|key| key.expose()),
            Some("from-process")
        );
        assert_eq!(
            model.written_params["litellm_metadata"],
            serde_yaml_ng::from_str::<Value>("{nested: os.environ/PROCESS_KEY}").unwrap()
        );
    }

    #[rstest]
    #[case::unset_everywhere("general_settings: {}\n", "{}", true)]
    #[case::stored("general_settings: {}\n", "supported_db_objects: [mcp]", false)]
    #[case::the_file_shadows_the_stored_list(
        "general_settings:\n  supported_db_objects: [models]\n",
        "supported_db_objects: [mcp]",
        true
    )]
    fn the_stored_models_load_as_the_layered_supported_db_objects_say(
        #[case] file: &str,
        #[case] stored: &str,
        #[case] loads: bool,
    ) {
        let rows = SettingsRows {
            general_settings: object(stored),
            ..SettingsRows::default()
        };

        let (overlaid, _) = document(file).overlay(&rows);

        assert_eq!(
            overlaid.supported_db_objects().loads(DbObject::Models),
            loads
        );
    }
}
