//! The config the proxy stores in its database, read at boot and layered into the config file the
//! way the Python proxy layers it when `store_model_in_db` is on: the `LiteLLM_Config` settings
//! rows under the file before any `os.environ/` reference is read, then the
//! `LiteLLM_ProxyModelTable` rows added to its models with the `LiteLLM_CredentialsTable`
//! credentials filled in, each row reading only the references Python reads in it. The poller in
//! `reload.rs` reads and layers it again the same way.
//!
//! The runtime flags the admin UI saves in `LiteLLM_UISettings` are layered under the file whenever
//! the gateway has a database, `store_model_in_db` or not, since the proxy syncs them at startup
//! whenever it has one (`sync_ui_settings_to_general_settings`). The poller reads them again only
//! while `store_model_in_db` is on, as the proxy does on each reload.
//!
//! With `store_model_in_db` off the proxy still loads its guardrails and policies from the
//! database, at startup and on each reload (`reload_guardrails_and_policies_from_db`), and still
//! runs a scheduled model cost map reload (`check_periodic_reloads`), so boot reads which of them
//! it holds into [`StoredConfig::Unused`] and the poller reads that again.
//!
//! Every stored string is decrypted the way Python decrypts it before it is layered in: each
//! top-level string of a model's `litellm_params` (`_resolve_db_litellm_param`), each credential
//! value (`decrypted_or_stored`) and each stored variable (`decrypt_and_set_db_env_variables`). A
//! value that does not decrypt is kept as stored, since Python stores plain text beside
//! ciphertexts.
//!
//! Boot never fails over the database. When `store_model_in_db` is on and the stored config
//! cannot be read, or the settings rows that may turn it on cannot be read, the Rust app runs
//! the file alone and [`StoredConfig::Unread`] has `admit` refuse every request until a later read
//! loads it.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use litellm_at_rest::{AtRestKey, KeyDerivation, KeyError};
use litellm_config::{
    Config, Object, Value,
    db::{
        models::{DbCredential, DbModel, MissingCredential},
        settings::{Section, SettingsRows, UiSettings},
        switches::{DbObject, FipsMode, store_model_in_db},
    },
};
use litellm_config_load::Document;
use litellm_env::Lookup;
use litellm_error::Report;
use litellm_repositories::{
    ConfigParam, ConfigRepository, Credential, CredentialRepository, Database, ProxyModel,
    ProxyModelRepository, RawJson, StoredObjects, StoredObjectsRepository, UiSettingsRepository,
};
use litellm_secret_value::SecretValue;
use litellm_secrets::SecretResolver;

use crate::{
    Error, Resources,
    reload::{Off, Source},
};

const SALT_KEY: &str = "LITELLM_SALT_KEY";
const MASTER_KEY: &str = "LITELLM_MASTER_KEY";

/// What reads every `os.environ/` reference of the config, made fresh for each resolve.
pub(crate) type Secrets = dyn Fn() -> SecretResolver + Send + Sync;

/// Whether the config the proxy stores in its database is part of the config the Rust app runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredConfig {
    /// `store_model_in_db` is off, so the proxy reads no config from its database. It still loads
    /// its guardrails and policies from it, so this holds which kinds of stored object the
    /// database holds, `None` when they could not be read.
    Unused(Option<StoredObjects>),
    /// It is on and the database was read, so the config holds what it stores, beside which kinds
    /// of the other objects the proxy loads with it the database holds.
    Loaded(StoredObjects),
    /// It is on, or the settings rows that may turn it on could not be read, and the database could
    /// not be read, so the Rust app runs the file alone and serves nothing.
    Unread,
    /// It is off and the UI settings could not be read or layered in, so the Rust app runs the
    /// file alone and serves nothing. No stored model is ever loaded for it.
    UiSettingsUnread,
}

/// Whether `objects` holds an `object` the proxy loads beside the stored config into something a
/// request the Rust app serves reaches, while the Rust app does not read it. The stored
/// `mcp_semantic_tool_filter` and `websearch_interception_params` are `litellm_settings` keys, so
/// the settings check reads them in the layered config instead, and the Rust app reads the rest.
pub(crate) fn holds(objects: StoredObjects, object: DbObject) -> bool {
    let StoredObjects {
        default_on_guardrails,
        policy_attachments,
        tool_policies,
        cache_settings,
        config_overrides,
        anthropic_beta_headers_reload,
        model_cost_map_reload,
    } = objects;
    match object {
        DbObject::Guardrails => default_on_guardrails,
        DbObject::Policies => policy_attachments,
        DbObject::Tools => tool_policies,
        DbObject::CacheSettings => cache_settings,
        DbObject::ConfigOverrides => config_overrides,
        DbObject::AnthropicBetaHeaders => anthropic_beta_headers_reload,
        DbObject::ModelCostMap => model_cost_map_reload,
        DbObject::SemanticFilterSettings
        | DbObject::WebsearchInterceptionSettings
        | DbObject::Models
        | DbObject::Mcp
        | DbObject::VectorStores
        | DbObject::VectorStoreIndexes
        | DbObject::Agents
        | DbObject::PassThroughEndpoints
        | DbObject::Prompts
        | DbObject::SearchTools
        | DbObject::SsoSettings => false,
    }
}

/// Whether the proxy loads `object` from its database with `store_model_in_db` off, as it does
/// its guardrails and policies (`reload_guardrails_and_policies_from_db`) and a scheduled model
/// cost map reload (`check_periodic_reloads`).
pub(crate) fn loaded_while_off(object: DbObject) -> bool {
    matches!(
        object,
        DbObject::Guardrails | DbObject::Policies | DbObject::ModelCostMap
    )
}

/// Each kind of object the proxy loads with `store_model_in_db` off that `objects` holds.
pub(crate) fn held_while_off(objects: StoredObjects) -> Vec<DbObject> {
    <DbObject as strum::VariantArray>::VARIANTS
        .iter()
        .copied()
        .filter(|object| loaded_while_off(*object) && holds(objects, *object))
        .collect()
}

/// A config the Rust app is built from, and whether it holds the config the proxy stores in its
/// database.
pub struct Loaded {
    pub config: Config,
    pub stored: StoredConfig,
    /// Where the poller reads the stored config again, `None` when the gateway has no database to
    /// read it from, or when it could tell neither whether `store_model_in_db` is on nor read
    /// the UI settings with it off.
    pub source: Option<Source>,
}

/// The stored config one read found, every string decrypted.
#[derive(Clone, Default)]
pub(crate) struct Fetched {
    pub(crate) settings: SettingsRows,
    pub(crate) models: Vec<DbModel>,
    pub(crate) credentials: Vec<DbCredential>,
    pub(crate) objects: StoredObjects,
}

/// The rows the stored config is read from.
pub(crate) trait StoredRows {
    async fn find_settings(&self) -> Result<Vec<ConfigParam>, litellm_db::Error>;
    async fn find_models(&self) -> Result<Vec<ProxyModel>, litellm_db::Error>;
    async fn find_credentials(&self) -> Result<Vec<Credential>, litellm_db::Error>;
    async fn find_ui_settings(&self) -> Result<Option<RawJson>, litellm_db::Error>;
    async fn find_objects(&self) -> Result<StoredObjects, litellm_db::Error>;
}

impl StoredRows for Database {
    async fn find_settings(&self) -> Result<Vec<ConfigParam>, litellm_db::Error> {
        let sections: Vec<String> = <Section as strum::VariantArray>::VARIANTS
            .iter()
            .map(|section| <&str>::from(*section).to_owned())
            .collect();
        ConfigRepository::new(self.clone())
            .find_many(&sections)
            .await
    }

    async fn find_models(&self) -> Result<Vec<ProxyModel>, litellm_db::Error> {
        ProxyModelRepository::new(self.clone()).find_all().await
    }

    async fn find_credentials(&self) -> Result<Vec<Credential>, litellm_db::Error> {
        CredentialRepository::new(self.clone()).find_all().await
    }

    async fn find_ui_settings(&self) -> Result<Option<RawJson>, litellm_db::Error> {
        UiSettingsRepository::new(self.clone()).find().await
    }

    async fn find_objects(&self) -> Result<StoredObjects, litellm_db::Error> {
        StoredObjectsRepository::new(self.clone()).find().await
    }
}

/// The config at `path` with the config the proxy stores in its database layered in when
/// `store_model_in_db` is on. Only a config file that does not load fails, never the database.
/// When it is on, the database pool boot read it with is kept in the [`Source`] the poller reads
/// it again from.
pub(crate) async fn load(path: &Path, secrets: Arc<Secrets>) -> Result<Loaded, Error> {
    let document = Document::read(path)?;
    let file = document.clone().resolve(secrets()).await?;
    let resources = Resources::build(&file)?;
    let environment = resources.environment.clone();
    let connected = crate::db::connect(&file, &resources.secrets).await?;
    let unreadable = matches!(connected, crate::db::Connected::Unread);
    let Some((pools, database)) = connected.pools() else {
        let on = store_model_in_db(
            file.general_settings.store_model_in_db,
            &*environment,
            &SettingsRows::default(),
        );
        if on {
            tracing::warn!(
                "store_model_in_db is on and the gateway has no database to read it from, so python answers every request"
            );
        }
        return Ok(without_pools(file, on, unreadable));
    };
    let key = salt_key(&*environment, &file);
    let switched_on = store_model_in_db(
        file.general_settings.store_model_in_db,
        &*environment,
        &SettingsRows::default(),
    );
    let (loaded, fetched) = load_stored_config(
        document.clone(),
        file,
        &*environment,
        &database,
        &key,
        &*secrets,
    )
    .await;
    let readable = match (reads_again(loaded.stored), loaded.stored) {
        (false, _) => None,
        (true, StoredConfig::Unused(_)) => Some(key.ok().flatten()),
        (true, _) => key.ok(),
    };
    let Some(key) = readable else {
        pools.close().await;
        return Ok(loaded);
    };
    let off = match loaded.stored {
        StoredConfig::Unused(_) => Some(Off::new(loaded.config.clone(), loaded.stored)),
        _ => None,
    };
    let source = Source::new(
        document,
        key,
        switched_on,
        secrets,
        database,
        pools,
        fetched,
        off,
    );
    Ok(Loaded {
        source: Some(source),
        ..loaded
    })
}

/// Whether the poller reads the database again after boot ended in `stored`. With
/// `store_model_in_db` on it reads the stored config, as the proxy reloads it, whether boot could
/// read it or not. With it off it reads only which guardrails and policies the database holds, as
/// the proxy reloads only those, and not at all when the UI settings left every request to Python.
fn reads_again(stored: StoredConfig) -> bool {
    match stored {
        StoredConfig::Loaded(_) | StoredConfig::Unread | StoredConfig::Unused(_) => true,
        StoredConfig::UiSettingsUnread => false,
    }
}

/// `document` with the config stored in `rows` layered in, and what the read found when it was.
/// When `store_model_in_db` is off only the UI settings are, and when there are none it is `file`,
/// the same document resolved alone. A UI settings row that cannot be read leaves every request to
/// Python, since one of its flags may change how the proxy answers. `environment` is the file's
/// `environment_variables` in front of the process environment.
pub(crate) async fn load_stored_config(
    document: Document,
    file: Config,
    environment: &dyn Lookup,
    rows: &impl StoredRows,
    key: &Result<Option<AtRestKey>, Unkeyed>,
    secrets: &Secrets,
) -> (Loaded, Option<Fetched>) {
    let switched_on = file.general_settings.store_model_in_db;
    let readable_key = key.as_ref().ok().and_then(Option::as_ref);
    let ui_settings = match rows.find_ui_settings().await {
        Ok(column) => Some(column.map(|column| UiSettings::from_json(column.get()))),
        Err(error) => {
            tracing::warn!(
                error = %Report::new(&error),
                "could not read the UI settings the proxy stores in its database"
            );
            None
        }
    };
    let settings = match rows.find_settings().await {
        Ok(found) => settings_rows(&found, readable_key),
        Err(error) => {
            tracing::warn!(
                error = %Report::new(&error),
                "could not read the settings the proxy stores in its database, so whether store_model_in_db is on is unknown and python answers every request"
            );
            return (without_stored(file, true), None);
        }
    };
    let on = store_model_in_db(switched_on, environment, &settings);
    let ui_settings = match (on, ui_settings) {
        (_, Some(ui_settings)) => ui_settings,
        (true, None) => return (without_stored(file, true), None),
        (false, None) => return (ui_settings_unread(file), None),
    };
    if !on {
        let objects = objects_while_off(rows).await;
        return (
            with_ui_settings(document, file, ui_settings, objects, secrets).await,
            None,
        );
    }
    let settings = SettingsRows {
        ui_settings: ui_settings.unwrap_or_default(),
        ..settings
    };
    let key = match key {
        Ok(key) => key.as_ref(),
        Err(error) => {
            tracing::warn!(
                error = %Report::new(error),
                "the stored config cannot be decrypted the way the proxy decrypts it, so python answers every request"
            );
            return (without_stored(file, true), None);
        }
    };
    let fetched = match fetch(&document, settings, rows, key).await {
        Ok(fetched) => fetched,
        Err(error) => {
            tracing::warn!(
                error = %Report::new(&error),
                "could not read the models the proxy stores in its database, so python answers every request until a later read loads them"
            );
            return (without_stored(file, true), None);
        }
    };
    match build(document, &fetched, secrets).await {
        Ok(config) => (
            Loaded {
                config,
                stored: StoredConfig::Loaded(fetched.objects),
                source: None,
            },
            Some(fetched),
        ),
        Err(error) => {
            tracing::warn!(
                error = %Report::new(&error),
                "the config with the stored config layered in does not load, so python answers every request until a later read loads it"
            );
            (without_stored(file, true), None)
        }
    }
}

/// Which kinds of stored object `rows` hold, for a proxy with `store_model_in_db` off, `None` when
/// they cannot be read.
pub(crate) async fn objects_while_off(rows: &impl StoredRows) -> Option<StoredObjects> {
    match rows.find_objects().await {
        Ok(objects) => Some(objects),
        Err(error) => {
            tracing::warn!(
                error = %Report::new(&error),
                "could not read which guardrails and policies the proxy stores in its database, so python answers every request until a later read finds them"
            );
            None
        }
    }
}

/// `document` with only the UI settings layered in, for a proxy that reads no other stored
/// config, or `file` when the UI never saved settings, beside the stored `objects` it loads anyway.
async fn with_ui_settings(
    document: Document,
    file: Config,
    ui_settings: Option<UiSettings>,
    objects: Option<StoredObjects>,
    secrets: &Secrets,
) -> Loaded {
    let Some(ui_settings) = ui_settings else {
        return Loaded {
            config: file,
            stored: StoredConfig::Unused(objects),
            source: None,
        };
    };
    match ui_settings_only(document, ui_settings, secrets).await {
        Ok(config) => Loaded {
            config,
            stored: StoredConfig::Unused(objects),
            source: None,
        },
        Err(error) => {
            tracing::warn!(
                error = %Report::new(&error),
                "the config with the stored UI settings layered in does not load, so python answers every request"
            );
            ui_settings_unread(file)
        }
    }
}

/// The config `document` describes with only `ui_settings` layered in, what a proxy with
/// `store_model_in_db` off serves.
pub(crate) async fn ui_settings_only(
    document: Document,
    ui_settings: UiSettings,
    secrets: &Secrets,
) -> Result<Config, litellm_config_load::Error> {
    let rows = SettingsRows {
        ui_settings,
        ..SettingsRows::default()
    };
    document.overlay(&rows).0.resolve(secrets()).await
}

/// `file` alone, for a proxy that reads no stored config but whose UI settings could not be read
/// or layered in. One of their flags may change how the proxy answers, so Python answers every
/// request. Nothing reads the stored config again for it, as the proxy reloads only with
/// `store_model_in_db` on.
fn ui_settings_unread(file: Config) -> Loaded {
    Loaded {
        config: file,
        stored: StoredConfig::UiSettingsUnread,
        source: None,
    }
}

/// `file` alone, which leaves every request to Python when `on`. Off, it is for a gateway with no
/// database, which holds no stored object.
/// What boot serves when the gateway has no pool, `unreadable` when the config names a database
/// it cannot sign in to. With `store_model_in_db` off the proxy may still load guardrails and
/// policies from that database, so they count as held.
fn without_pools(file: Config, on: bool, unreadable: bool) -> Loaded {
    if on || !unreadable {
        return without_stored(file, on);
    }
    tracing::warn!(
        "the gateway cannot read the database the proxy loads its guardrails and policies from, so python answers every request"
    );
    Loaded {
        config: file,
        stored: StoredConfig::Unused(None),
        source: None,
    }
}

fn without_stored(file: Config, on: bool) -> Loaded {
    Loaded {
        config: file,
        stored: match on {
            true => StoredConfig::Unread,
            false => StoredConfig::Unused(Some(StoredObjects::default())),
        },
        source: None,
    }
}

/// The stored models, credentials and other objects beside `settings`. The models are read only
/// when `supported_db_objects`, with the stored settings under the file, loads them.
pub(crate) async fn fetch(
    document: &Document,
    settings: SettingsRows,
    rows: &impl StoredRows,
    key: Option<&AtRestKey>,
) -> Result<Fetched, litellm_db::Error> {
    let (overlaid, _) = document.clone().overlay(&settings);
    let models: Vec<DbModel> = match overlaid.supported_db_objects().loads(DbObject::Models) {
        true => rows
            .find_models()
            .await?
            .into_iter()
            .filter_map(|row| stored_model(row, key))
            .collect(),
        false => Vec::new(),
    };
    let credentials: Vec<DbCredential> = rows
        .find_credentials()
        .await?
        .into_iter()
        .filter_map(|row| stored_credential(row, key))
        .collect();
    let objects = rows.find_objects().await?;
    Ok(Fetched {
        settings,
        models,
        credentials,
        objects,
    })
}

/// The config `document` describes with `fetched` layered in.
pub(crate) async fn build(
    document: Document,
    fetched: &Fetched,
    secrets: &Secrets,
) -> Result<Config, litellm_config_load::Error> {
    let (document, shadowed) = document.overlay(&fetched.settings);
    for shadowed in &shadowed {
        tracing::warn!(
            section = <&str>::from(shadowed.section),
            key = shadowed.key,
            "the config file sets this key, so the value the database stores for it is ignored"
        );
    }
    let (config, missing) = without_unloadable_models(
        document,
        fetched.models.clone(),
        fetched.credentials.clone(),
        secrets,
    )
    .await?;
    for missing in &missing {
        tracing::warn!(
            model_name = missing.model_name,
            credential_name = missing.credential_name,
            "a model names a credential neither the database nor the config file holds, so it is called without it"
        );
    }
    tracing::info!(
        models = config.model_list.len(),
        "loaded the config the proxy stores in its database"
    );
    Ok(config)
}

/// The config with every stored model in it, or, when that does not load, with the stored models
/// that load beside the file alone. Python skips a stored model whose params do not validate, so
/// one bad row does not keep every other model from being served.
async fn without_unloadable_models(
    document: Document,
    models: Vec<DbModel>,
    credentials: Vec<DbCredential>,
    secrets: &Secrets,
) -> Result<(Config, Box<[MissingCredential]>), litellm_config_load::Error> {
    let whole = resolve_with_stored(
        document.clone(),
        models.clone(),
        credentials.clone(),
        secrets,
    )
    .await;
    let Err(error) = whole else {
        return whole;
    };
    let stored = models.len();
    let mut loadable = Vec::with_capacity(stored);
    for model in models {
        let alone = resolve_with_stored(
            document.clone(),
            [model.clone()],
            credentials.clone(),
            secrets,
        )
        .await;
        match alone {
            Ok(_) => loadable.push(model),
            Err(error) => tracing::warn!(
                model_id = model.model_id,
                model_name = model.model_name,
                error = %Report::new(&error),
                "skipped a model stored in the database that does not load"
            ),
        }
    }
    if loadable.len() == stored {
        return Err(error);
    }
    resolve_with_stored(document, loadable, credentials, secrets).await
}

async fn resolve_with_stored(
    document: Document,
    models: impl IntoIterator<Item = DbModel>,
    credentials: impl IntoIterator<Item = DbCredential>,
    secrets: &Secrets,
) -> Result<(Config, Box<[MissingCredential]>), litellm_config_load::Error> {
    document
        .resolve_with_stored(secrets(), models, credentials)
        .await
}

/// Why the stored config cannot be decrypted the way the proxy decrypts it. The proxy refuses to
/// start over each of these, so the gateway never falls back to another key.
#[derive(Debug, thiserror::Error)]
pub(crate) enum Unkeyed {
    #[error("general_settings.fips_mode is not a boolean")]
    FipsModeNotABoolean,
    #[error("general_settings.fips_mode is on and LITELLM_SALT_KEY is not set")]
    NoSaltKeyInFipsMode,
    #[error("the salt key does not give a cipher key")]
    Key(#[from] KeyError),
}

/// The key the proxy decrypts stored values with, `None` when it decrypts nothing. With
/// `general_settings.fips_mode` on it is the KBKDF key of `LITELLM_SALT_KEY` alone, as
/// `fips_mode_refusal` and `_fips_at_rest_key` require. Otherwise `get_salt_key`: the SHA-256 key
/// of `LITELLM_SALT_KEY`, else of the master key the proxy runs with, which is the file's
/// `general_settings.master_key` with its `os.environ/` reference read, else
/// `LITELLM_MASTER_KEY`.
fn salt_key(environment: &dyn Lookup, file: &Config) -> Result<Option<AtRestKey>, Unkeyed> {
    let salt_key = environment.get(SALT_KEY).map(SecretValue::new);
    match FipsMode::of(&file.general_settings) {
        FipsMode::NotABoolean => Err(Unkeyed::FipsModeNotABoolean),
        FipsMode::On => {
            let salt_key = salt_key.ok_or(Unkeyed::NoSaltKeyInFipsMode)?;
            Ok(Some(AtRestKey::derive(
                &salt_key,
                KeyDerivation::FipsKbkdf,
            )?))
        }
        FipsMode::Off => Ok(salt_key
            .or_else(|| file.general_settings.master_key.clone())
            .or_else(|| environment.get(MASTER_KEY).map(SecretValue::new))
            .map(|salt_key| AtRestKey::derive(&salt_key, KeyDerivation::Sha256))
            .transpose()?),
    }
}

/// `value` decrypted when it is a string that decrypts under `key`, and as stored otherwise.
fn decrypt_value(value: Value, key: Option<&AtRestKey>) -> Value {
    match (value, key) {
        (Value::String(stored), Some(key)) => {
            Value::String(key.decrypt_or_original(&stored).into_value().into_owned())
        }
        (value, _) => value,
    }
}

/// A JSON column read as an object, `None` when it holds anything else.
fn object(column: &RawJson) -> Option<BTreeMap<String, Value>> {
    serde_json::from_str(column.get()).ok()
}

fn decrypted_object(column: &RawJson, key: Option<&AtRestKey>) -> Option<Object> {
    Some(
        object(column)?
            .into_iter()
            .map(|(name, value)| (name, decrypt_value(value, key)))
            .collect(),
    )
}

/// The settings rows by section. A row that is `null` or not an object is an empty section, and
/// a stored variable that is not a string is left out, as `os.environ` takes only strings.
pub(crate) fn settings_rows(rows: &[ConfigParam], key: Option<&AtRestKey>) -> SettingsRows {
    let section = |section: Section| {
        rows.iter()
            .find(|row| row.param_name == <&str>::from(section))
            .and_then(|row| row.param_value.as_ref())
            .and_then(object)
            .unwrap_or_default()
    };
    SettingsRows {
        general_settings: section(Section::GeneralSettings).into_iter().collect(),
        router_settings: section(Section::RouterSettings).into_iter().collect(),
        litellm_settings: section(Section::LitellmSettings).into_iter().collect(),
        environment_variables: section(Section::EnvironmentVariables)
            .into_iter()
            .filter_map(|(name, value)| match decrypt_value(value, key) {
                Value::String(text) => Some((name, SecretValue::new(text))),
                _ => None,
            })
            .collect(),
        ui_settings: UiSettings::default(),
    }
}

/// The row with its params decrypted. Python skips a row whose `litellm_params` is not an object.
fn stored_model(row: ProxyModel, key: Option<&AtRestKey>) -> Option<DbModel> {
    let Some(litellm_params) = decrypted_object(&row.litellm_params, key) else {
        tracing::warn!(
            model_id = row.model_id,
            model_name = row.model_name,
            "skipped a model stored in the database whose litellm_params is not an object"
        );
        return None;
    };
    Some(DbModel {
        model_id: row.model_id,
        model_name: row.model_name,
        litellm_params,
        model_info: row
            .model_info
            .as_ref()
            .and_then(object)
            .unwrap_or_default()
            .into_iter()
            .collect(),
        blocked: row.blocked,
    })
}

/// The row with its values decrypted. Python drops every stored credential when one row does not
/// validate, and only that row is skipped here.
fn stored_credential(row: Credential, key: Option<&AtRestKey>) -> Option<DbCredential> {
    let Some(credential_values) = decrypted_object(&row.credential_values, key) else {
        tracing::warn!(
            credential_name = row.credential_name,
            "skipped a credential stored in the database whose credential_values is not an object"
        );
        return None;
    };
    Some(DbCredential {
        credential_name: row.credential_name,
        credential_values,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use litellm_at_rest::Algorithm;
    use rstest::rstest;

    use super::*;
    use crate::test_support::{Rows, Variables, credential, environment, model, secrets, setting};

    const MASTER_KEY: &str = "sk-master";
    const FILE: &str = "model_list:\n  - model_name: file\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n";
    const ON: &str = "general_settings:\n  store_model_in_db: true\n";
    const STORED: &str = r#"{"model": "anthropic/claude-haiku-5-5", "api_key": "stored-key"}"#;

    fn encrypted(salt_key: &str, plaintext: &str) -> String {
        AtRestKey::derive(
            &SecretValue::new(salt_key.to_owned()),
            KeyDerivation::Sha256,
        )
        .unwrap()
        .encrypt(plaintext, Algorithm::XSalsa20Poly1305)
        .unwrap()
    }

    fn params_with_api_key(api_key: &str) -> String {
        format!(r#"{{"model": "anthropic/claude", "api_key": "{api_key}"}}"#)
    }

    /// The config file `yaml` with `rows` layered in, with `variables` as the process environment.
    async fn layered_over(yaml: &str, rows: &Rows, variables: Variables) -> Loaded {
        let mut file = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        file.write_all(yaml.as_bytes()).unwrap();
        let document = Document::read(file.path()).unwrap();
        let config = document
            .clone()
            .resolve(secrets(variables)())
            .await
            .unwrap();
        let key = salt_key(&environment(variables), &config);
        load_stored_config(
            document,
            config,
            &environment(variables),
            rows,
            &key,
            &secrets(variables),
        )
        .await
        .0
    }

    fn served(loaded: &Loaded) -> (StoredConfig, Vec<&str>) {
        (
            loaded.stored,
            loaded
                .config
                .model_list
                .iter()
                .map(|model| model.model_name.as_str())
                .collect(),
        )
    }

    fn rows_with(general_settings: Option<&str>, models: bool, credentials: bool) -> Rows {
        Rows {
            settings: Some(
                general_settings
                    .map(|value| setting("general_settings", value))
                    .into_iter()
                    .collect(),
            ),
            models: models.then(|| vec![model("stored", STORED)]),
            credentials: credentials.then(Vec::new),
            ui_settings: Ok(None),
            ..Rows::default()
        }
    }

    #[rstest]
    #[case::off_everywhere(FILE, rows_with(None, true, true), (StoredConfig::Unused(Some(StoredObjects::default())), vec!["file"]))]
    #[case::off_beside_a_default_on_guardrail(
        FILE,
        Rows {
            objects: Ok(StoredObjects { default_on_guardrails: true, ..StoredObjects::default() }),
            ..rows_with(None, true, true)
        },
        (
            StoredConfig::Unused(Some(StoredObjects { default_on_guardrails: true, ..StoredObjects::default() })),
            vec!["file"]
        )
    )]
    #[case::off_with_the_stored_objects_unreadable(
        FILE,
        Rows { objects: Err(()), ..rows_with(None, true, true) },
        (StoredConfig::Unused(None), vec!["file"])
    )]
    #[case::on_in_the_file(
        &format!("{FILE}{ON}"),
        rows_with(None, true, true),
        (StoredConfig::Loaded(StoredObjects::default()), vec!["file", "stored"])
    )]
    #[case::on_in_the_stored_row(
        FILE,
        rows_with(Some(r#"{"store_model_in_db": true}"#), true, true),
        (StoredConfig::Loaded(StoredObjects::default()), vec!["file", "stored"])
    )]
    #[case::settings_unreadable_while_the_file_says_nothing(
        FILE,
        Rows::default(),
        (StoredConfig::Unread, vec!["file"])
    )]
    #[case::settings_unreadable_while_on(
        &format!("{FILE}{ON}"),
        Rows::default(),
        (StoredConfig::Unread, vec!["file"])
    )]
    #[case::models_unreadable(
        &format!("{FILE}{ON}"),
        rows_with(None, false, true),
        (StoredConfig::Unread, vec!["file"])
    )]
    #[case::credentials_unreadable(
        &format!("{FILE}{ON}"),
        rows_with(None, true, false),
        (StoredConfig::Unread, vec!["file"])
    )]
    #[case::models_left_out_by_supported_db_objects(
        &format!("{FILE}{ON}  supported_db_objects: [mcp]\n"),
        rows_with(None, false, true),
        (StoredConfig::Loaded(StoredObjects::default()), vec!["file"])
    )]
    #[tokio::test]
    async fn the_stored_config_is_layered_in_only_when_store_model_in_db_is_on_and_it_reads(
        #[case] yaml: &str,
        #[case] rows: Rows,
        #[case] expected: (StoredConfig, Vec<&str>),
    ) {
        let loaded = layered_over(yaml, &rows, &[]).await;

        assert_eq!(served(&loaded), expected);
    }

    #[rstest]
    #[case::under_the_master_key(
        &[],
        params_with_api_key(&encrypted(MASTER_KEY, "decrypted-key")),
        Some("decrypted-key")
    )]
    #[case::under_the_salt_key(
        &[("LITELLM_SALT_KEY", "salt")],
        params_with_api_key(&encrypted("salt", "decrypted-key")),
        Some("decrypted-key")
    )]
    #[case::under_another_key_kept_as_stored(
        &[("LITELLM_SALT_KEY", "salt")],
        params_with_api_key(&encrypted(MASTER_KEY, "same")),
        None
    )]
    #[case::an_encrypted_reference_read_from_the_environment(
        &[("PROVIDER_KEY", "from-environment")],
        params_with_api_key(&encrypted(MASTER_KEY, "os.environ/PROVIDER_KEY")),
        Some("from-environment")
    )]
    #[case::a_reference_to_an_encrypted_stored_variable(
        &[],
        params_with_api_key("os.environ/STORED_KEY"),
        Some("from-stored-variable")
    )]
    #[case::an_encrypted_credential(
        &[],
        r#"{"model": "anthropic/claude", "litellm_credential_name": "stored-credential"}"#.to_owned(),
        Some("from-credential")
    )]
    #[tokio::test]
    async fn every_stored_string_is_decrypted_with_the_salt_key_before_its_reference_is_read(
        #[case] variables: Variables,
        #[case] litellm_params: String,
        #[case] api_key: Option<&str>,
    ) {
        let rows = Rows {
            settings: Some(vec![
                setting("general_settings", r#"{"store_model_in_db": true}"#),
                setting(
                    "environment_variables",
                    &format!(
                        r#"{{"STORED_KEY": "{}"}}"#,
                        encrypted(MASTER_KEY, "from-stored-variable")
                    ),
                ),
            ]),
            models: Some(vec![model("stored", &litellm_params)]),
            credentials: Some(vec![credential(
                "stored-credential",
                &format!(
                    r#"{{"api_key": "{}"}}"#,
                    encrypted(MASTER_KEY, "from-credential")
                ),
            )]),
            ui_settings: Ok(None),
            ..Rows::default()
        };
        let file = format!("model_list: []\ngeneral_settings:\n  master_key: {MASTER_KEY}\n");

        let loaded = layered_over(&file, &rows, variables).await;

        let stored = loaded.config.model_list[0]
            .litellm_params
            .api_key
            .as_ref()
            .map(|key| key.expose().to_owned());
        let written: BTreeMap<String, String> = serde_json::from_str(&litellm_params).unwrap();
        let expected = api_key.or(written.get("api_key").map(String::as_str));
        assert_eq!(stored.as_deref(), expected);
    }

    #[rstest]
    #[tokio::test]
    async fn a_stored_variable_reaches_the_key_limiter() {
        let rows = Rows {
            settings: Some(vec![
                setting("general_settings", r#"{"store_model_in_db": true}"#),
                setting(
                    "environment_variables",
                    r#"{"LITELLM_RATE_LIMIT_WINDOW_SIZE": "3600"}"#,
                ),
            ]),
            ..rows_with(None, true, true)
        };

        let loaded = layered_over(FILE, &rows, &[]).await;
        let state = crate::AppState::build(&loaded.config, &litellm_config::Environment::default())
            .await
            .unwrap();

        assert_eq!(
            (loaded.stored, state.key_limiter.window_size()),
            (StoredConfig::Loaded(StoredObjects::default()), 3600)
        );
        state.close().await;
    }

    #[rstest]
    #[case::params_that_are_not_an_object(r#""anthropic/claude""#)]
    #[case::params_that_do_not_load(r#"{"model": ["not", "text"]}"#)]
    #[tokio::test]
    async fn a_stored_model_that_does_not_load_is_skipped_and_the_others_are_served(
        #[case] litellm_params: &str,
    ) {
        let rows = Rows {
            models: Some(vec![model("bad", litellm_params), model("stored", STORED)]),
            ..rows_with(None, true, true)
        };

        let loaded = layered_over(&format!("{FILE}{ON}"), &rows, &[]).await;

        assert_eq!(
            served(&loaded),
            (
                StoredConfig::Loaded(StoredObjects::default()),
                vec!["file", "stored"]
            )
        );
    }

    const FORWARD_HEADERS: &str = r#"{"forward_client_headers_to_llm_api": true}"#;
    const UNLOADABLE_FLAG: &str = r#"{"forward_client_headers_to_llm_api": ["not", "a", "flag"]}"#;

    #[rstest]
    #[case::store_model_in_db_on(
        &format!("{FILE}{ON}"),
        Ok(Some(FORWARD_HEADERS)),
        StoredConfig::Loaded(StoredObjects::default()),
        Some(true)
    )]
    #[case::store_model_in_db_off(
        FILE,
        Ok(Some(FORWARD_HEADERS)),
        StoredConfig::Unused(Some(StoredObjects::default())),
        Some(true)
    )]
    #[case::saved_as_json_text(
        FILE,
        Ok(Some(r#""{\"forward_client_headers_to_llm_api\": true}""#)),
        StoredConfig::Unused(Some(StoredObjects::default())),
        Some(true)
    )]
    #[case::the_file_wins(
        "general_settings:\n  forward_client_headers_to_llm_api: false\n",
        Ok(Some(FORWARD_HEADERS)),
        StoredConfig::Unused(Some(StoredObjects::default())),
        Some(false)
    )]
    #[case::no_row(
        FILE,
        Ok(None),
        StoredConfig::Unused(Some(StoredObjects::default())),
        None
    )]
    #[case::unreadable_with_store_model_in_db_off(FILE, Err(()), StoredConfig::UiSettingsUnread, None)]
    #[case::unloadable_with_store_model_in_db_off(
        FILE,
        Ok(Some(UNLOADABLE_FLAG)),
        StoredConfig::UiSettingsUnread,
        None
    )]
    #[case::unreadable_with_store_model_in_db_on(
        &format!("{FILE}{ON}"),
        Err(()),
        StoredConfig::Unread,
        None
    )]
    #[tokio::test]
    async fn the_ui_settings_flags_are_layered_under_the_file(
        #[case] yaml: &str,
        #[case] ui_settings: Result<Option<&'static str>, ()>,
        #[case] stored: StoredConfig,
        #[case] forward: Option<bool>,
    ) {
        let rows = Rows {
            ui_settings,
            ..rows_with(None, true, true)
        };

        let loaded = layered_over(yaml, &rows, &[]).await;

        assert_eq!(
            (
                loaded.stored,
                loaded
                    .config
                    .general_settings
                    .forward_client_headers_to_llm_api
            ),
            (stored, forward)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_ui_settings_flag_python_honors_sends_requests_to_python() {
        let rows = Rows {
            ui_settings: Ok(Some(r#"{"forward_llm_provider_auth_headers": true}"#)),
            ..rows_with(None, true, true)
        };
        let loaded = layered_over(FILE, &rows, &[]).await;
        let admit = std::sync::Arc::new(crate::admit::Admit::over(&loaded.config, vec![]));
        let request = axum::extract::Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .body(axum::body::Body::from(r#"{"model": "file"}"#))
            .unwrap();

        let refused = admit
            .admit(request)
            .await
            .err()
            .map(|(_, reason)| reason.over);

        assert_eq!(
            refused.as_deref(),
            Some("general_settings.forward_llm_provider_auth_headers")
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_model_its_credentials_oidc_key_may_not_reach_is_left_to_python() {
        let rows = Rows {
            models: Some(vec![model(
                "bound",
                r#"{"model": "anthropic/claude", "litellm_credential_name": "shared", "api_base": "https://elsewhere.example"}"#,
            )]),
            credentials: Some(vec![credential(
                "shared",
                r#"{"api_key": "oidc/env/TOKEN", "api_base": "https://bound.example"}"#,
            )]),
            ..rows_with(None, true, true)
        };
        let loaded =
            layered_over(&format!("{FILE}{ON}  master_key: sk-gateway\n"), &rows, &[]).await;
        let stored = &loaded.config.model_list[1];
        let admit = std::sync::Arc::new(crate::admit::Admit::over(&loaded.config, vec![]));
        let request = axum::extract::Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-gateway")
            .body(axum::body::Body::from(r#"{"model": "bound"}"#))
            .unwrap();

        let refused = admit
            .admit(request)
            .await
            .err()
            .map(|(_, reason)| (reason.why, reason.over));

        assert_eq!(stored.model_name, "bound");
        assert!(stored.litellm_params.api_key.is_none());
        assert_eq!(
            refused,
            Some((
                crate::admit::Refused::Model,
                "model_list.litellm_params.litellm_credential_name".into()
            ))
        );
    }

    const FIPS_SALT_KEY: &str = "a-salt-key-of-enough-bytes";

    fn fips_encrypted(plaintext: &str) -> String {
        AtRestKey::derive(
            &SecretValue::new(FIPS_SALT_KEY.to_owned()),
            KeyDerivation::FipsKbkdf,
        )
        .unwrap()
        .encrypt(plaintext, Algorithm::Aes256Gcm)
        .unwrap()
    }

    #[rstest]
    #[case::fips_mode_decrypts_a_value_written_in_fips_mode(
        "true",
        &[("LITELLM_SALT_KEY", FIPS_SALT_KEY)],
        StoredConfig::Loaded(StoredObjects::default()),
        Some("fips-key")
    )]
    #[case::fips_mode_without_a_salt_key_is_unread(
        "true",
        &[],
        StoredConfig::Unread,
        None
    )]
    #[case::fips_mode_with_a_short_salt_key_is_unread(
        "true",
        &[("LITELLM_SALT_KEY", "short")],
        StoredConfig::Unread,
        None
    )]
    #[case::fips_mode_that_is_not_a_boolean_is_unread(
        "'yes'",
        &[("LITELLM_SALT_KEY", FIPS_SALT_KEY)],
        StoredConfig::Unread,
        None
    )]
    #[case::fips_mode_off_keeps_the_value_it_cannot_decrypt(
        "false",
        &[("LITELLM_SALT_KEY", FIPS_SALT_KEY)],
        StoredConfig::Loaded(StoredObjects::default()),
        None
    )]
    #[tokio::test]
    async fn fips_mode_decrypts_with_the_kbkdf_key_of_the_salt_key_or_reads_nothing(
        #[case] fips_mode: &str,
        #[case] variables: Variables,
        #[case] stored: StoredConfig,
        #[case] decrypted: Option<&str>,
    ) {
        let ciphertext = fips_encrypted("fips-key");
        let rows = Rows {
            models: Some(vec![model("stored", &params_with_api_key(&ciphertext))]),
            ..rows_with(None, true, true)
        };
        let file = format!("{FILE}{ON}  master_key: {MASTER_KEY}\n  fips_mode: {fips_mode}\n");

        let loaded = layered_over(&file, &rows, variables).await;

        let api_key = loaded
            .config
            .model_list
            .iter()
            .find(|model| model.model_name == "stored")
            .and_then(|model| model.litellm_params.api_key.as_ref())
            .map(|key| key.expose().to_owned());
        let expected = match stored {
            StoredConfig::Loaded(_) => Some(decrypted.unwrap_or(&ciphertext).to_owned()),
            _ => None,
        };
        assert_eq!((loaded.stored, api_key), (stored, expected));
    }

    #[rstest]
    #[case::store_model_in_db_off_and_the_ui_settings_unreadable(
        FILE,
        Err(()),
        (StoredConfig::UiSettingsUnread, false)
    )]
    #[case::store_model_in_db_off_and_the_ui_settings_unloadable(
        FILE,
        Ok(Some(UNLOADABLE_FLAG)),
        (StoredConfig::UiSettingsUnread, false)
    )]
    #[case::store_model_in_db_off(FILE, Ok(None), (StoredConfig::Unused(Some(StoredObjects::default())), true))]
    #[case::store_model_in_db_on_and_the_ui_settings_unreadable(
        &format!("{FILE}{ON}"),
        Err(()),
        (StoredConfig::Unread, true)
    )]
    #[case::store_model_in_db_on(&format!("{FILE}{ON}"), Ok(None), (StoredConfig::Loaded(StoredObjects::default()), true))]
    #[tokio::test]
    async fn the_database_is_read_again_unless_the_ui_settings_leave_every_request_to_python(
        #[case] yaml: &str,
        #[case] ui_settings: Result<Option<&'static str>, ()>,
        #[case] expected: (StoredConfig, bool),
    ) {
        let rows = Rows {
            ui_settings,
            ..rows_with(None, true, true)
        };

        let loaded = layered_over(yaml, &rows, &[]).await;

        assert_eq!((loaded.stored, reads_again(loaded.stored)), expected);
        assert_eq!(
            served(&loaded).1,
            vec!["file"]
                .into_iter()
                .chain(matches!(expected.0, StoredConfig::Loaded(_)).then_some("stored"))
                .collect::<Vec<_>>()
        );
    }

    #[rstest]
    #[case::off_with_no_database(
        false,
        false,
        StoredConfig::Unused(Some(StoredObjects::default()))
    )]
    #[case::off_with_a_database_the_gateway_cannot_sign_in_to(
        true,
        false,
        StoredConfig::Unused(None)
    )]
    #[case::on_with_no_database(false, true, StoredConfig::Unread)]
    #[case::on_with_a_database_the_gateway_cannot_sign_in_to(true, true, StoredConfig::Unread)]
    fn without_a_pool_an_unreadable_database_counts_as_holding_what_the_proxy_loads(
        #[case] unreadable: bool,
        #[case] on: bool,
        #[case] expected: StoredConfig,
    ) {
        let loaded = without_pools(Config::default(), on, unreadable);

        assert_eq!((loaded.stored, loaded.source.is_none()), (expected, true));
    }
}
