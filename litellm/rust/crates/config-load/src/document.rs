//! The config file as one document, with the config the proxy stores in its database layered in
//! the way `ProxyConfig.get_config` and `add_deployment` leave the Python proxy's config. The
//! stored settings rows go under the file before its `os.environ/` references are read. The stored
//! models go in after, each reading a reference only where `_resolve_db_litellm_param` does, so
//! `os.environ/` text a stored row holds anywhere else stays text.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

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
pub struct Document {
    value: Value,
    file_success_logger: Option<(String, PathBuf)>,
}

fn local_success_logger(document: &Value) -> Option<&str> {
    let entries = document
        .get("litellm_settings")?
        .get("success_callback")?
        .as_sequence()?;
    let [entry] = entries.as_slice() else {
        return None;
    };
    let name = entry.as_str()?;
    let identifier = |part: &str| {
        let mut chars = part.chars();
        chars
            .next()
            .is_some_and(|c| c == '_' || c.is_ascii_alphabetic())
            && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
    };
    (name.contains('.') && name.split('.').all(identifier)).then_some(name)
}

impl Document {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let value = includes::load(path)?;
        let file_success_logger =
            local_success_logger(&value).map(|name| (name.to_owned(), path.to_owned()));
        Ok(Self {
            value,
            file_success_logger,
        })
    }

    /// The typed config, with every `os.environ/` reference read through `secrets` and the
    /// config's `environment_variables` in front of the environment `secrets` reads. That same
    /// environment is put under the config, so a key the config leaves unset is read from its
    /// variable.
    pub async fn resolve(self, secrets: SecretResolver) -> Result<Config, Error> {
        let process = secrets.environment();
        let (document, _) = environ::resolve(self.value, secrets).await?;
        typed(document, process, self.file_success_logger)
    }

    /// [`Self::resolve`] with `models` added to the model list and every model's named credential
    /// filled in, and the credential names neither source holds. A stored model reads only its
    /// top-level `litellm_params` references, through the same layered environment as the file,
    /// and stored credential values stay as stored, as in Python.
    pub async fn resolve_with_stored(
        self,
        secrets: SecretResolver,
        models: impl IntoIterator<Item = DbModel>,
        credentials: impl IntoIterator<Item = DbCredential>,
    ) -> Result<(Config, Box<[MissingCredential]>), Error> {
        let process = secrets.environment();
        let (document, layered) = environ::resolve(self.value, secrets).await?;
        let layered = &layered;
        let mut resolved = Vec::new();
        for model in models {
            resolved.push(
                model
                    .resolve(|reference| async move { environ::read(&reference, layered).await })
                    .await?,
            );
        }
        let merged = models::merge(document, resolved, credentials)?;
        for withheld in &merged.withheld_secrets {
            tracing::warn!(
                model_name = withheld.model_name,
                credential_name = withheld.credential_name,
                "a model calls a host its credential's oidc/ api_key is not bound to, so the key is left out and python answers the model"
            );
        }
        Ok((
            typed(merged.document, process, self.file_success_logger)?,
            merged.missing_credentials,
        ))
    }

    /// The document with the stored settings rows under it, and the stored keys the file
    /// shadows.
    pub fn overlay(self, rows: &SettingsRows) -> (Self, Box<[Shadowed]>) {
        let overlaid = settings::overlay(self.value, rows);
        (
            Self {
                value: overlaid.document,
                ..self
            },
            overlaid.shadowed,
        )
    }

    /// The keys of `section` and the value each holds, which after [`Self::overlay`] is the
    /// stored value when the file leaves the key unset.
    pub fn section(&self, section: &str) -> impl Iterator<Item = (&str, &Value)> {
        self.value
            .get(section)
            .and_then(Value::as_mapping)
            .into_iter()
            .flatten()
            .filter_map(|(key, value)| Some((key.as_str()?, value)))
    }

    /// `general_settings.supported_db_objects` as the document sets it, which after
    /// [`Self::overlay`] is the stored value when the file leaves it unset.
    pub fn supported_db_objects(&self) -> SupportedDbObjects {
        SupportedDbObjects::written(
            self.value
                .get("general_settings")
                .and_then(|general| general.get("supported_db_objects")),
        )
    }
}

/// The resolved `document` as the typed config, with its `environment_variables` in front of
/// `process` under it, so a key the config leaves unset is read from its variable, and `process`
/// alone under the keys the proxy reads before it exports `environment_variables`.
fn typed(
    document: Value,
    process: Arc<dyn Lookup + Send + Sync>,
    file_success_logger: Option<(String, PathBuf)>,
) -> Result<Config, Error> {
    let success_callback_config_file = file_success_logger
        .filter(|(name, _)| local_success_logger(&document) == Some(name.as_str()))
        .map(|(_, path)| path);
    let config = Config {
        success_callback_config_file,
        ..Config::from_value(document)?
    };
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
        Document {
            value: litellm_yaml::from_str(yaml).unwrap(),
            file_success_logger: None,
        }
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
    #[case::file_wins("{success_callback: [hooks.local_logger]}", Some("hooks.local_logger"))]
    #[case::database_only("{}", None)]
    #[case::indirect("{success_callback: [os.environ/LOGGER]}", None)]
    #[case::several("{success_callback: [hooks.one, hooks.two]}", None)]
    #[case::remote("{success_callback: [s3://bucket/hooks.logger]}", None)]
    #[tokio::test]
    async fn only_a_literal_local_success_logger_keeps_the_config_file_for_imports(
        secrets: SecretResolver,
        #[case] settings: &str,
        #[case] expected: Option<&str>,
    ) {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), format!("litellm_settings: {settings}")).unwrap();
        let rows = SettingsRows {
            litellm_settings: object("success_callback: [hooks.from_database]"),
            environment_variables: BTreeMap::from([(
                "LOGGER".to_owned(),
                SecretValue::new("hooks.from_database".to_owned()),
            )]),
            ..SettingsRows::default()
        };
        let (document, _) = Document::read(file.path()).unwrap().overlay(&rows);
        let config = document.resolve(secrets).await.unwrap();
        let logger = config
            .success_callback_config_file
            .as_deref()
            .and_then(|path| {
                let [name] = config.litellm_settings.success_callback.as_deref()? else {
                    return None;
                };
                Some((path, name.as_str()?))
            });
        assert_eq!(logger, expected.map(|name| (file.path(), name)));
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
