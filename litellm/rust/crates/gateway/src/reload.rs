//! Reads the config the proxy stores in its database again while serving, every
//! `general_settings.proxy_config_reload_interval_seconds`, as Python's `add_deployment` job does,
//! and swaps what [`Live`] serves when it changed.
//!
//! Each poll reads the settings rows, the models and the credentials the way boot reads them
//! (`stored.rs`). Rows equal to the ones last served change nothing, so most polls build nothing.
//! Otherwise the config is layered again from the file boot read and the new rows, a new
//! [`Served`] is built from it over the parts the process keeps (`AppState::next`), and `Live`
//! swaps to it. What changed is logged by model id, credential name and settings key, never by
//! value.
//!
//! A stored setting one of the parts the process keeps across swaps is built from, such as a
//! Redis, the database or the license, is read at boot only. Every read that finds one set
//! differently from boot warns, by name, that it takes a restart.
//!
//! Python's guards against a database blip emptying the router hold here too
//! (`_update_llm_router` and `_delete_deployment` in `proxy_server.py`). A poll whose model or
//! credential read fails changes nothing. A poll whose settings read fails keeps the settings it
//! last served and deletes no model, only adding and updating. A config that does not build keeps
//! the current one. The first read that loads lifts `db_config_not_loaded`, since the swap builds
//! `Admit` over [`StoredConfig::Loaded`]. A poll that finds the database came to hold or stopped
//! holding a kind of stored object the gateway does not read swaps too, so `admit` follows it.
//!
//! With `store_model_in_db` off the proxy reloads only its guardrails and policies, so each poll
//! reads only which of them the database holds ([`Off`]) and swaps when that changed.

use std::{
    collections::{BTreeMap, BTreeSet},
    pin::Pin,
    sync::Arc,
    time::Duration,
};

use futures_util::stream::BoxStream;
use litellm_at_rest::AtRestKey;
use litellm_config::{
    Config, Value,
    db::{
        models::DbModel,
        settings::{Section, SettingsRows, UiSettings},
        switches::{DbObject, store_model_in_db},
    },
};
use litellm_config_load::Document;
use litellm_db::Pools;
use litellm_error::Report;
use litellm_redis_store::config_sync::{self, Heard};
use litellm_repositories::{Database, StoredObjects};
use tokio::{sync::Mutex, task::JoinHandle, time::MissedTickBehavior};

use crate::{
    Error, Live, Served, StoredConfig,
    config_sync::{Pacing, listen, uniform},
    stored::{self, Fetched, Secrets, StoredRows, holds},
};

/// Python falls back to this when `proxy_config_reload_interval_seconds` is unset or not
/// positive.
const DEFAULT_EVERY: Duration = Duration::from_secs(30);

/// The stored `general_settings` the coordination Redis and the database pools are built from.
const RESTART_GENERAL_SETTINGS: [&str; 8] = [
    "coordination_redis",
    "database_connect_timeout",
    "database_connection_pool_limit",
    "database_connection_timeout",
    "database_disable_prepared_statements",
    "database_max_idle_connection_lifetime",
    "database_socket_timeout",
    "database_url",
];

/// How often the stored config is read again, `general_settings.proxy_config_reload_interval_seconds`
/// as boot loaded it, which `PROXY_CONFIG_RELOAD_INTERVAL_SECONDS` fills when the config leaves it
/// unset.
pub fn reload_every(config: &Config) -> Duration {
    match config.general_settings.proxy_config_reload_interval_seconds {
        Some(seconds @ 1..) => Duration::from_secs(seconds.unsigned_abs()),
        _ => DEFAULT_EVERY,
    }
}

/// Whether a part the process keeps across swaps (`AppState::next`) is built from the stored
/// `key` of `section`: a Redis client, the database pools or the license. No stored
/// `litellm_settings` key the proxy applies reaches one.
fn restarts(section: Section, key: &str) -> bool {
    match section {
        Section::GeneralSettings => RESTART_GENERAL_SETTINGS.contains(&key),
        Section::RouterSettings => key.starts_with("redis_") || key == "cache_kwargs",
        Section::LitellmSettings => false,
        Section::EnvironmentVariables => {
            key.starts_with("REDIS_")
                || key.starts_with("DATABASE_")
                || matches!(
                    key,
                    "LITELLM_LICENSE" | "IAM_TOKEN_DB_AUTH" | "AZURE_POSTGRESQL_AUTH"
                )
        }
    }
}

/// The settings a kept part is built from that `now` holds differently from `booted`, as
/// `section.key`. Both are the file document with stored settings layered in, so a key the file
/// sets never counts.
fn restart_only(booted: &Document, now: &Document) -> Vec<String> {
    <Section as strum::VariantArray>::VARIANTS
        .iter()
        .flat_map(|&section| {
            let name = <&str>::from(section);
            let kept = |document: &Document| -> BTreeMap<String, Value> {
                document
                    .section(name)
                    .filter(|(key, _)| restarts(section, key))
                    .map(|(key, value)| (key.to_owned(), value.clone()))
                    .collect()
            };
            changed_keys(&kept(booted), &kept(now))
                .into_iter()
                .map(move |key| format!("{name}.{key}"))
        })
        .collect()
}

/// Where the stored config is read again: the database boot read it from, over the pool boot
/// opened, which lives as long as the poller.
pub struct Source {
    reading: Reading,
    database: Database,
    pools: Pools,
}

impl Source {
    #[expect(
        clippy::too_many_arguments,
        reason = "each is a separate part of what boot read, and the poller reads on from all of them"
    )]
    pub(crate) fn new(
        document: Document,
        key: Option<AtRestKey>,
        switched_on: bool,
        secrets: Arc<Secrets>,
        database: Database,
        pools: Pools,
        served: Option<Fetched>,
        off: Option<Off>,
    ) -> Self {
        let booted = booted_document(&document, served.as_ref());
        Self {
            reading: Reading {
                document,
                booted,
                key,
                switched_on,
                off,
                secrets,
                served,
            },
            database,
            pools,
        }
    }

    /// Reads the stored config again every `every`, and soon after each change the proxy
    /// announces on the coordination Redis `live` serves with, until [`Poller::stop`], and swaps
    /// `live` to what `rebuild` builds from each config that changed, given the [`Served`] it
    /// replaces. Both go through one [`Reloader`], so they never read at once and always agree on
    /// what is served. Without a coordination Redis only the poll runs, as Python then neither
    /// publishes nor subscribes, and with `store_model_in_db` off, as Python then subscribes to
    /// nothing.
    pub fn reload_on<R, F>(self, every: Duration, live: Arc<Live>, rebuild: R) -> Poller
    where
        R: Fn(Config, StoredConfig, Arc<Served>) -> F + Send + Sync + 'static,
        F: Future<Output = Result<Served, Error>> + Send + 'static,
    {
        let heard = live
            .current()
            .state
            .redis
            .coordination
            .as_ref()
            .filter(|_| self.reading.off.is_none())
            .map(|client| config_sync::subscribe(client, client.namespace().as_str()));
        tracing::info!(
            every_seconds = every.as_secs(),
            on_redis_changes = heard.is_some(),
            "reading the config the proxy stores in its database again on an interval"
        );
        let reloader = Arc::new(Reloader {
            reading: Mutex::new(self.reading),
            rows: self.database,
            live,
            rebuild,
        });
        Poller {
            tasks: reloader.spawn(every, heard),
            pools: self.pools,
        }
    }
}

/// The running poll task and Redis listener.
pub struct Poller {
    tasks: Vec<JoinHandle<()>>,
    pools: Pools,
}

impl Poller {
    /// Stops polling and listening, dropping a read that is under way before it swaps, and closes
    /// the pool the reads go through.
    pub async fn stop(self) {
        for task in &self.tasks {
            task.abort();
        }
        for task in self.tasks {
            match task.await {
                Err(error) if !error.is_cancelled() => tracing::warn!(
                    error = %Report::new(&error),
                    "a task that reads the stored config again did not stop cleanly"
                ),
                _ => (),
            }
        }
        self.pools.close().await;
    }
}

/// The one [`Reading`] every trigger reads the stored config through, one read at a time.
pub(crate) struct Reloader<S, R> {
    reading: Mutex<Reading>,
    rows: S,
    live: Arc<Live>,
    rebuild: R,
}

impl<S, R, F> Reloader<S, R>
where
    S: StoredRows,
    R: Fn(Config, StoredConfig, Arc<Served>) -> F,
    F: Future<Output = Result<Served, Error>>,
{
    pub(crate) async fn reload(&self) -> Reloaded {
        self.reading
            .lock()
            .await
            .reload(&self.rows, &self.live, &self.rebuild)
            .await
    }
}

impl<R, F> Reloader<Database, R>
where
    R: Fn(Config, StoredConfig, Arc<Served>) -> F + Send + Sync + 'static,
    F: Future<Output = Result<Served, Error>> + Send + 'static,
{
    /// [`Reloader::reload`] on the heap, since its future is too deep for a spawned task to lay
    /// out inline in a release build.
    fn boxed_reload(&self) -> Pin<Box<dyn Future<Output = Reloaded> + Send + '_>> {
        Box::pin(self.reload())
    }

    /// Starts the poll every `every`, and the listener on `heard` when there is one.
    fn spawn(
        self: Arc<Self>,
        every: Duration,
        heard: Option<BoxStream<'static, Heard>>,
    ) -> Vec<JoinHandle<()>> {
        let polls = self.clone();
        let poll = litellm_call_scope::spawn_detached(async move {
            let mut ticks = tokio::time::interval_at(tokio::time::Instant::now() + every, every);
            ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
            loop {
                ticks.tick().await;
                polls.boxed_reload().await;
            }
        });
        let listener = heard.map(|heard| {
            litellm_call_scope::spawn_detached(listen(heard, Pacing::PYTHON, uniform, move || {
                let reloader = self.clone();
                async move {
                    reloader.boxed_reload().await;
                }
            }))
        });
        std::iter::once(poll).chain(listener).collect()
    }
}

/// The file document with the stored settings boot read layered in, the file alone when boot
/// could not read them.
fn booted_document(document: &Document, served: Option<&Fetched>) -> Document {
    let none = SettingsRows::default();
    let settings = served.map_or(&none, |served| &served.settings);
    document.clone().overlay(settings).0
}

/// What the stored config is layered from on each read, and what the last read the Rust app
/// serves found.
pub(crate) struct Reading {
    document: Document,
    /// What the parts the process keeps were built from, see [`restart_only`].
    booted: Document,
    key: Option<AtRestKey>,
    /// Whether the file or `STORE_MODEL_IN_DB` turns `store_model_in_db` on, without the stored
    /// `general_settings` row.
    switched_on: bool,
    /// What the Rust app serves once boot or a read found `store_model_in_db` off, after which
    /// only the guardrails and policies are read again.
    off: Option<Off>,
    secrets: Arc<Secrets>,
    /// `None` until a read loads, so while boot could not read the stored config.
    served: Option<Fetched>,
}

/// What a proxy with `store_model_in_db` off serves: the config it was built from, which never
/// changes, and whether it holds the stored guardrails and policies, the one part a read changes.
pub(crate) struct Off {
    config: Config,
    stored: StoredConfig,
}

impl Off {
    pub(crate) fn new(config: Config, stored: StoredConfig) -> Self {
        Self { config, stored }
    }
}

/// How one poll ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Reloaded {
    /// A read failed, so nothing changed.
    Unread,
    /// The rows are the ones served, so nothing was built.
    Unchanged,
    /// The config the rows describe could not be built, so the current one is kept.
    Unbuilt,
    Swapped,
    /// `store_model_in_db` is off and the UI settings left every request to Python, so nothing
    /// is read. When a read finds it off after boot could not tell, it ends this way too, and the
    /// Rust app serves the file with only the UI settings, as the proxy does.
    Off,
}

impl Reading {
    /// Reads `rows` and swaps `live` to what `rebuild` builds when they changed.
    pub(crate) async fn reload<R, F>(
        &mut self,
        rows: &impl StoredRows,
        live: &Live,
        rebuild: &R,
    ) -> Reloaded
    where
        R: Fn(Config, StoredConfig, Arc<Served>) -> F,
        F: Future<Output = Result<Served, Error>>,
    {
        if self.off.is_some() {
            return self.reload_objects(rows, live, rebuild).await;
        }
        let Some(fetched) = self.read(rows).await else {
            return Reloaded::Unread;
        };
        let no_variables = |_: &str| None::<String>;
        if self.served.is_none()
            && !self.switched_on
            && !store_model_in_db(None, &no_variables, &fetched.settings)
        {
            return self
                .off(fetched.settings.ui_settings, fetched.objects, live, rebuild)
                .await;
        }
        self.warn_restart_only(&fetched.settings);
        let changes = Changes::between(self.served.as_ref(), &fetched);
        if self.served.is_some() && changes.is_empty() {
            return Reloaded::Unchanged;
        }
        changes.log();
        let config = match stored::build(self.document.clone(), &fetched, &*self.secrets).await {
            Ok(config) => config,
            Err(error) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "the config with the changed stored config layered in does not load, so the gateway keeps serving the one it has"
                );
                return Reloaded::Unbuilt;
            }
        };
        let objects = fetched.objects;
        let swapped = live
            .swap(|current| rebuild(config, StoredConfig::Loaded(objects), current))
            .await;
        match swapped {
            Ok(_) => {
                self.served = Some(fetched);
                Reloaded::Swapped
            }
            Err(error) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not build the Rust app from the changed stored config, so the gateway keeps serving the one it has"
                );
                Reloaded::Unbuilt
            }
        }
    }

    /// Warns about each stored setting a kept part is built from that `settings` holds differently
    /// from boot, by name, never by value.
    fn warn_restart_only(&self, settings: &SettingsRows) -> Vec<String> {
        let (now, _) = self.document.clone().overlay(settings);
        let differ = restart_only(&self.booted, &now);
        if !differ.is_empty() {
            tracing::warn!(
                settings = differ.join(", "),
                "a stored setting the gateway reads only at boot differs from the value it started with, so it takes a restart to apply"
            );
        }
        differ
    }

    /// Swaps `live` to the file with only `ui_settings` layered in beside the stored `objects`, or
    /// to the file alone over [`StoredConfig::UiSettingsUnread`] when they do not load, for a
    /// `store_model_in_db` boot found off once it could read the settings. Python decided the same
    /// at startup from its own read, so it serves no stored model and reloads only its guardrails
    /// and policies, which later reads follow.
    async fn off<R, F>(
        &mut self,
        ui_settings: UiSettings,
        objects: StoredObjects,
        live: &Live,
        rebuild: &R,
    ) -> Reloaded
    where
        R: Fn(Config, StoredConfig, Arc<Served>) -> F,
        F: Future<Output = Result<Served, Error>>,
    {
        tracing::info!(
            "store_model_in_db is off, so the gateway serves the config file with only the UI settings and stops reading the stored config"
        );
        let (config, stored) = match stored::ui_settings_only(
            self.document.clone(),
            ui_settings,
            &*self.secrets,
        )
        .await
        {
            Ok(config) => (config, StoredConfig::Unused(Some(objects))),
            Err(error) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "the config with the stored UI settings layered in does not load, so python answers every request"
                );
                match self.document.clone().resolve((self.secrets)()).await {
                    Ok(file) => (file, StoredConfig::UiSettingsUnread),
                    Err(error) => {
                        tracing::warn!(
                            error = %Report::new(&error),
                            "the config file does not load, so python answers every request"
                        );
                        return Reloaded::Unbuilt;
                    }
                }
            }
        };
        match live
            .swap(|current| rebuild(config.clone(), stored, current))
            .await
        {
            Ok(_) => {
                self.off = Some(Off::new(config, stored));
                Reloaded::Off
            }
            Err(error) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not build the Rust app from the config file, so python answers every request"
                );
                Reloaded::Unbuilt
            }
        }
    }

    /// Reads which guardrails and policies `rows` hold again, for a proxy with `store_model_in_db`
    /// off, which reloads them on the same interval, and swaps `live` when that changed so `admit`
    /// follows it. A read that fails keeps what `admit` decided from, so when boot could not read
    /// them either, Python keeps answering every request until a read does.
    async fn reload_objects<R, F>(
        &mut self,
        rows: &impl StoredRows,
        live: &Live,
        rebuild: &R,
    ) -> Reloaded
    where
        R: Fn(Config, StoredConfig, Arc<Served>) -> F,
        F: Future<Output = Result<Served, Error>>,
    {
        let Some(Off {
            config,
            stored: StoredConfig::Unused(was),
        }) = &self.off
        else {
            return Reloaded::Off;
        };
        let Some(now) = stored::objects_while_off(rows).await else {
            return Reloaded::Unread;
        };
        let now_held = stored::held_while_off(now);
        if was.is_some_and(|was| stored::held_while_off(was) == now_held) {
            return Reloaded::Unchanged;
        }
        tracing::info!(
            held = now_held
                .iter()
                .map(|object| <&str>::from(*object))
                .collect::<Vec<_>>()
                .join(", "),
            "the stored objects the proxy loads with store_model_in_db off changed"
        );
        let config = config.clone();
        let stored = StoredConfig::Unused(Some(now));
        match live
            .swap(|current| rebuild(config.clone(), stored, current))
            .await
        {
            Ok(_) => {
                self.off = Some(Off::new(config, stored));
                Reloaded::Swapped
            }
            Err(error) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not build the Rust app from the changed stored objects, so the gateway keeps serving the one it has"
                );
                Reloaded::Unbuilt
            }
        }
    }

    /// The stored config `rows` hold now, `None` when it cannot be read. When only the settings
    /// rows cannot be read, the settings last served stand in for them and no model served is
    /// dropped, as Python skips deletions when its config read fails. When only the UI settings
    /// row cannot be read, the UI settings last served stand in for it, as Python keeps the flags
    /// it has when that read fails.
    async fn read(&self, rows: &impl StoredRows) -> Option<Fetched> {
        let key = self.key.as_ref();
        let ui_settings = match (rows.find_ui_settings().await, &self.served) {
            (Ok(column), _) => column
                .map(|column| UiSettings::from_json(column.get()))
                .unwrap_or_default(),
            (Err(error), Some(served)) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not read the UI settings the proxy stores in its database, so this read keeps the ones it last served"
                );
                served.settings.ui_settings.clone()
            }
            (Err(error), None) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not read the UI settings the proxy stores in its database"
                );
                return None;
            }
        };
        let (settings, deletes) = match (rows.find_settings().await, &self.served) {
            (Ok(found), _) => (
                SettingsRows {
                    ui_settings,
                    ..stored::settings_rows(&found, key)
                },
                true,
            ),
            (Err(error), Some(served)) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not read the settings the proxy stores in its database, so this read keeps the settings and every model it last served"
                );
                (
                    SettingsRows {
                        ui_settings,
                        ..served.settings.clone()
                    },
                    false,
                )
            }
            (Err(error), None) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not read the settings the proxy stores in its database"
                );
                return None;
            }
        };
        let fetched = match stored::fetch(&self.document, settings, rows, key).await {
            Ok(fetched) => fetched,
            Err(error) => {
                tracing::warn!(
                    error = %Report::new(&error),
                    "could not read the models the proxy stores in its database, so the gateway keeps serving the ones it has"
                );
                return None;
            }
        };
        match (deletes, &self.served) {
            (false, Some(served)) => Some(without_deletes(fetched, &served.models)),
            _ => Some(fetched),
        }
    }
}

/// `fetched` with every model of `served` it no longer holds put back.
fn without_deletes(fetched: Fetched, served: &[DbModel]) -> Fetched {
    let read: BTreeSet<&str> = fetched
        .models
        .iter()
        .map(|model| model.model_id.as_str())
        .collect();
    let kept: Vec<DbModel> = served
        .iter()
        .filter(|model| !read.contains(model.model_id.as_str()))
        .cloned()
        .collect();
    Fetched {
        models: fetched.models.iter().cloned().chain(kept).collect(),
        ..fetched
    }
}

/// What differs between two reads of the stored config, by name only.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Changes {
    added: Vec<String>,
    updated: Vec<String>,
    removed: Vec<String>,
    credentials: Vec<String>,
    settings: Vec<String>,
    objects: Vec<String>,
}

impl Changes {
    /// From what the Rust app serves, nothing when boot could not read it, to `now`.
    fn between(served: Option<&Fetched>, now: &Fetched) -> Self {
        let empty = Fetched::default();
        let before = served.unwrap_or(&empty);
        let models = |fetched: &Fetched| -> BTreeMap<String, Model> {
            fetched
                .models
                .iter()
                .map(|model| (model.model_id.clone(), Model(model.clone())))
                .collect()
        };
        let (old, new) = (models(before), models(now));
        let credentials = |fetched: &Fetched| -> BTreeMap<String, BTreeMap<String, Value>> {
            fetched
                .credentials
                .iter()
                .map(|credential| {
                    (
                        credential.credential_name.clone(),
                        (*credential.credential_values).clone(),
                    )
                })
                .collect()
        };
        let (was, is) = (&before.settings, &now.settings);
        let settings = [
            (
                "general_settings",
                changed_keys(&*was.general_settings, &*is.general_settings),
            ),
            (
                "router_settings",
                changed_keys(&*was.router_settings, &*is.router_settings),
            ),
            (
                "litellm_settings",
                changed_keys(&*was.litellm_settings, &*is.litellm_settings),
            ),
            (
                "environment_variables",
                changed_keys(&was.environment_variables, &is.environment_variables),
            ),
            (
                "ui_settings",
                changed_keys(&**was.ui_settings, &**is.ui_settings),
            ),
        ]
        .into_iter()
        .flat_map(|(section, keys)| keys.into_iter().map(move |key| format!("{section}.{key}")))
        .collect();
        Self {
            added: new
                .keys()
                .filter(|id| !old.contains_key(*id))
                .cloned()
                .collect(),
            updated: changed_keys(&old, &new)
                .into_iter()
                .filter(|id| old.contains_key(id) && new.contains_key(id))
                .collect(),
            removed: old
                .keys()
                .filter(|id| !new.contains_key(*id))
                .cloned()
                .collect(),
            credentials: changed_keys(&credentials(before), &credentials(now)),
            settings,
            objects: objects(before.objects, now.objects),
        }
    }

    fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    fn log(&self) {
        tracing::info!(
            added = self.added.join(", "),
            updated = self.updated.join(", "),
            removed = self.removed.join(", "),
            credentials = self.credentials.join(", "),
            settings = self.settings.join(", "),
            objects = self.objects.join(", "),
            "the config the proxy stores in its database changed"
        );
    }
}

/// Each kind of stored object the database came to hold or stopped holding.
fn objects(was: StoredObjects, is: StoredObjects) -> Vec<String> {
    <DbObject as strum::VariantArray>::VARIANTS
        .iter()
        .filter(|object| holds(was, **object) != holds(is, **object))
        .map(|object| <&str>::from(*object).to_owned())
        .collect()
}

/// A stored model compared by everything the config is built from.
struct Model(DbModel);

impl PartialEq for Model {
    fn eq(&self, other: &Self) -> bool {
        let (this, that) = (&self.0, &other.0);
        this.model_name == that.model_name
            && *this.litellm_params == *that.litellm_params
            && *this.model_info == *that.model_info
            && this.blocked == that.blocked
    }
}

/// The keys `before` and `after` hold different values under, one of them none.
fn changed_keys<V: PartialEq>(
    before: &BTreeMap<String, V>,
    after: &BTreeMap<String, V>,
) -> Vec<String> {
    let keys: BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    keys.into_iter()
        .filter(|key| before.get(*key) != after.get(*key))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{convert::Infallible, io::Write};

    use axum::{body::Body, extract::Request, response::Response};
    use litellm_config::Environment;
    use rstest::rstest;

    use super::*;
    use crate::{
        Admit, AppState,
        stored::load_stored_config,
        test_support::{Rows, credential, environment, model, secrets, setting},
    };

    const FILE: &str = "model_list:\n  - model_name: file\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: file-key\ngeneral_settings:\n  master_key: gateway-key\n  store_model_in_db: true\n";

    fn params(api_key: &str) -> String {
        format!(r#"{{"model": "anthropic/claude-haiku-5-5", "api_key": "{api_key}"}}"#)
    }

    /// The stored rows: `models` by name with the api key each is called with, a stored variable
    /// and a credential.
    fn stored(models: &[(&str, &str)], variable: &str, credential_key: &str) -> Rows {
        Rows {
            settings: Some(vec![setting(
                "environment_variables",
                &format!(r#"{{"STORED_VARIABLE": "{variable}"}}"#),
            )]),
            models: Some(
                models
                    .iter()
                    .map(|(name, api_key)| model(name, &params(api_key)))
                    .collect(),
            ),
            credentials: Some(vec![credential(
                "shared",
                &format!(r#"{{"api_key": "{credential_key}"}}"#),
            )]),
            ui_settings: Ok(None),
            ..Rows::default()
        }
    }

    fn serving(models: &[(&str, &str)]) -> Rows {
        stored(models, "value", "credential-key")
    }

    fn rust()
    -> impl tower::Service<Request, Response = Response, Error = Infallible, Future: Send + 'static>
    + Clone
    + Send
    + Sync
    + 'static {
        tower::service_fn(|_: Request| async { Ok::<_, Infallible>(Response::new(Body::empty())) })
    }

    async fn rebuild(
        config: Config,
        stored: StoredConfig,
        current: Arc<Served>,
    ) -> Result<Served, Error> {
        let state = current.state.next(&config).await?;
        let admit = Admit::new(&config, &state, stored, crate::Companion::Python);
        Ok(Served::new(state, Some(Arc::new(admit)), rust()))
    }

    const OFF_FILE: &str = "model_list:\n  - model_name: file\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: file-key\ngeneral_settings:\n  master_key: gateway-key\n";

    fn document() -> Document {
        document_of(FILE)
    }

    fn document_of(text: &str) -> Document {
        let mut file = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        file.write_all(text.as_bytes()).unwrap();
        Document::read(file.path()).unwrap()
    }

    /// What the gateway serves once boot found `store_model_in_db` off and read `rows`, and the
    /// reading the poller goes on from.
    async fn booted_off(rows: &Rows) -> (Arc<Live>, Reading) {
        let document = document_of(OFF_FILE);
        let config = document.clone().resolve(secrets(&[])()).await.unwrap();
        let (loaded, _) = load_stored_config(
            document.clone(),
            config,
            &environment(&[]),
            rows,
            &Ok(None),
            &secrets(&[]),
        )
        .await;
        let state = AppState::build(&loaded.config, &Environment::default())
            .await
            .unwrap();
        let admit = Admit::new(
            &loaded.config,
            &state,
            loaded.stored,
            crate::Companion::Python,
        );
        let live = Live::new(Served::new(state, Some(Arc::new(admit)), rust()));
        let reading = Reading {
            booted: document.clone(),
            document,
            key: None,
            switched_on: false,
            off: Some(Off::new(loaded.config, loaded.stored)),
            secrets: Arc::new(secrets(&[])),
            served: None,
        };
        (Arc::new(live), reading)
    }

    fn off_rows(objects: Result<StoredObjects, ()>) -> Rows {
        Rows {
            settings: Some(Vec::new()),
            ui_settings: Ok(None),
            objects,
            ..Rows::default()
        }
    }

    const GUARDED: StoredObjects = StoredObjects {
        default_on_guardrails: true,
        policy_attachments: false,
        tool_policies: false,
        cache_settings: false,
        config_overrides: false,
        anthropic_beta_headers_reload: false,
        model_cost_map_reload: false,
    };

    const ATTACHED: StoredObjects = StoredObjects {
        policy_attachments: true,
        default_on_guardrails: false,
        ..GUARDED
    };

    const TOOLS: StoredObjects = StoredObjects {
        tool_policies: true,
        default_on_guardrails: false,
        ..GUARDED
    };

    const COST_MAP: StoredObjects = StoredObjects {
        model_cost_map_reload: true,
        default_on_guardrails: false,
        ..GUARDED
    };

    const NONE: StoredObjects = StoredObjects {
        default_on_guardrails: false,
        ..GUARDED
    };

    /// What the gateway serves once boot read `rows`, and the reading the poller goes on from.
    async fn booted(rows: &Rows) -> (Arc<Live>, Reading) {
        let document = document();
        let config = document.clone().resolve(secrets(&[])()).await.unwrap();
        let (loaded, served) = load_stored_config(
            document.clone(),
            config,
            &environment(&[]),
            rows,
            &Ok(None),
            &secrets(&[]),
        )
        .await;
        let state = AppState::build(&loaded.config, &Environment::default())
            .await
            .unwrap();
        let admit = Admit::new(
            &loaded.config,
            &state,
            loaded.stored,
            crate::Companion::Python,
        );
        let live = Live::new(Served::new(state, Some(Arc::new(admit)), rust()));
        let reading = Reading {
            booted: booted_document(&document, served.as_ref()),
            document,
            key: None,
            switched_on: true,
            off: None,
            secrets: Arc::new(secrets(&[])),
            served,
        };
        (Arc::new(live), reading)
    }

    /// Why `live` leaves a master key caller's `/v1/messages` request for `model` to Python.
    async fn refused_for(live: &Arc<Live>, model: &str) -> Option<&'static str> {
        let request = Request::post("/v1/messages")
            .header("authorization", "Bearer gateway-key")
            .body(Body::from(format!(
                r#"{{"model":"{model}","max_tokens":8,"messages":[]}}"#
            )))
            .unwrap();
        live.clone()
            .admit(request)
            .await
            .err()
            .map(|(_, why)| why.into())
    }

    /// The api key the router calls the stored model `name` with.
    fn api_key(live: &Live, name: &str) -> Option<String> {
        live.current()
            .state
            .inference
            .router
            .registry()
            .deployment(&format!("{name}-id"))
            .and_then(|deployment| deployment.params.api_key.clone())
            .map(|key| key.expose().to_owned())
    }

    async fn fetched(rows: &Rows) -> Fetched {
        let settings = stored::settings_rows(&rows.settings.clone().unwrap(), None);
        stored::fetch(&document(), settings, rows, None)
            .await
            .unwrap()
    }

    fn changes(
        added: &[&str],
        updated: &[&str],
        removed: &[&str],
        credentials: &[&str],
        settings: &[&str],
    ) -> Changes {
        let owned = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
        Changes {
            added: owned(added),
            updated: owned(updated),
            removed: owned(removed),
            credentials: owned(credentials),
            settings: owned(settings),
            objects: Vec::new(),
        }
    }

    /// `rows` with the database holding a default-on guardrail.
    fn guarded(rows: Rows) -> Rows {
        Rows {
            objects: Ok(StoredObjects {
                default_on_guardrails: true,
                ..StoredObjects::default()
            }),
            ..rows
        }
    }

    #[rstest]
    #[case::the_same_rows(serving(&[("a", "key-1")]), Changes::default())]
    #[case::a_model_added(
        serving(&[("a", "key-1"), ("b", "key-1")]),
        changes(&["b-id"], &[], &[], &[], &[])
    )]
    #[case::a_model_key_rotated(serving(&[("a", "key-2")]), changes(&[], &["a-id"], &[], &[], &[]))]
    #[case::a_model_removed(serving(&[]), changes(&[], &[], &["a-id"], &[], &[]))]
    #[case::a_credential_rotated(
        stored(&[("a", "key-1")], "value", "rotated"),
        changes(&[], &[], &[], &["shared"], &[])
    )]
    #[case::a_stored_variable_changed(
        stored(&[("a", "key-1")], "changed", "credential-key"),
        changes(&[], &[], &[], &[], &["environment_variables.STORED_VARIABLE"])
    )]
    #[case::a_guardrail_turned_on_for_every_request(
        guarded(serving(&[("a", "key-1")])),
        Changes { objects: vec!["guardrails".to_owned()], ..Changes::default() }
    )]
    #[tokio::test]
    async fn a_read_names_what_changed_by_model_id_credential_and_settings_key(
        #[case] now: Rows,
        #[case] expected: Changes,
    ) {
        let served = fetched(&serving(&[("a", "key-1")])).await;

        let changed = Changes::between(Some(&served), &fetched(&now).await);

        assert_eq!(changed, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn a_read_that_finds_the_rows_served_builds_nothing_and_swaps_nothing() {
        let rows = serving(&[("a", "key-1")]);
        let (live, mut reading) = booted(&rows).await;
        let before = live.current();

        let reloaded = reading.reload(&rows, &live, &rebuild).await;

        assert_eq!(reloaded, Reloaded::Unchanged);
        assert!(Arc::ptr_eq(&before, &live.current()));
    }

    #[rstest]
    #[case::a_model_added(
        serving(&[("a", "key-1"), ("b", "key-1")]),
        [None, None],
        [Some("key-1"), Some("key-1")]
    )]
    #[case::a_model_key_rotated(
        serving(&[("a", "key-2")]),
        [None, Some("model")],
        [Some("key-2"), None]
    )]
    #[case::a_model_removed(
        serving(&[]),
        [Some("model"), Some("model")],
        [None, None]
    )]
    #[tokio::test]
    async fn a_read_that_finds_changed_rows_swaps_to_a_config_built_from_them(
        #[case] now: Rows,
        #[case] refused: [Option<&str>; 2],
        #[case] keys: [Option<&str>; 2],
    ) {
        let (live, mut reading) = booted(&serving(&[("a", "key-1")])).await;

        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(reloaded, Reloaded::Swapped);
        assert_eq!(
            [
                refused_for(&live, "a").await,
                refused_for(&live, "b").await,
                refused_for(&live, "file").await
            ],
            [refused[0], refused[1], None]
        );
        assert_eq!(
            [api_key(&live, "a"), api_key(&live, "b")],
            keys.map(|key| key.map(str::to_owned))
        );
    }

    const FORWARD_HEADERS: &str = r#"{"forward_llm_provider_auth_headers": true}"#;

    #[rstest]
    #[tokio::test]
    async fn a_flag_set_through_the_ui_is_a_change_and_sends_requests_to_python() {
        let (live, mut reading) = booted(&serving(&[("a", "key-1")])).await;
        let now = Rows {
            ui_settings: Ok(Some(FORWARD_HEADERS)),
            ..serving(&[("a", "key-1")])
        };

        let read = reading.read(&now).await.unwrap();
        let changed = Changes::between(reading.served.as_ref(), &read);
        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(
            changed,
            changes(
                &[],
                &[],
                &[],
                &[],
                &["ui_settings.forward_llm_provider_auth_headers"]
            )
        );
        assert_eq!(reloaded, Reloaded::Swapped);
        assert_eq!(refused_for(&live, "a").await, Some("settings"));
    }

    #[rstest]
    #[tokio::test]
    async fn forwarding_client_headers_turned_on_through_the_ui_stays_served() {
        let (live, mut reading) = booted(&serving(&[("a", "key-1")])).await;
        let now = Rows {
            ui_settings: Ok(Some(r#"{"forward_client_headers_to_llm_api": true}"#)),
            ..serving(&[("a", "key-1")])
        };

        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(
            (reloaded, refused_for(&live, "a").await),
            (Reloaded::Swapped, None)
        );
    }

    #[rstest]
    #[case::a_guardrail_turned_on(
        serving(&[("a", "key-1")]),
        guarded(serving(&[("a", "key-1")])),
        Some("settings")
    )]
    #[case::the_guardrail_turned_off(
        guarded(serving(&[("a", "key-1")])),
        serving(&[("a", "key-1")]),
        None
    )]
    #[tokio::test]
    async fn a_read_that_finds_a_stored_object_come_or_gone_swaps_admit_to_follow_it(
        #[case] booted_rows: Rows,
        #[case] now: Rows,
        #[case] refused: Option<&str>,
    ) {
        let (live, mut reading) = booted(&booted_rows).await;

        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(reloaded, Reloaded::Swapped);
        assert_eq!(refused_for(&live, "a").await, refused);
    }

    #[rstest]
    #[tokio::test]
    async fn a_ui_settings_read_that_fails_keeps_the_flags_served() {
        let booted_rows = Rows {
            ui_settings: Ok(Some(FORWARD_HEADERS)),
            ..serving(&[("a", "key-1")])
        };
        let (live, mut reading) = booted(&booted_rows).await;
        let now = Rows {
            ui_settings: Err(()),
            ..serving(&[("a", "key-1")])
        };

        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(reloaded, Reloaded::Unchanged);
        assert_eq!(refused_for(&live, "a").await, Some("settings"));
    }

    #[rstest]
    #[tokio::test]
    async fn a_model_blocked_through_the_api_goes_to_python_after_the_next_read_and_back_once_unblocked()
     {
        let (live, mut reading) = booted(&serving(&[("a", "key-1")])).await;
        let blocked = Rows {
            models: Some(vec![litellm_repositories::ProxyModel {
                blocked: true,
                ..model("a", &params("key-1"))
            }]),
            ..serving(&[])
        };

        let block = reading.reload(&blocked, &live, &rebuild).await;
        let refused_while_blocked = refused_for(&live, "a").await;
        let unblock = reading
            .reload(&serving(&[("a", "key-1")]), &live, &rebuild)
            .await;

        assert_eq!(
            (block, refused_while_blocked, unblock),
            (Reloaded::Swapped, Some("model"), Reloaded::Swapped)
        );
        assert_eq!(refused_for(&live, "a").await, None);
    }

    #[rstest]
    #[tokio::test]
    async fn a_read_that_finds_store_model_in_db_off_after_boot_could_not_tell_serves_no_stored_model()
     {
        let (live, mut reading) = booted(&Rows::default()).await;
        reading.switched_on = false;
        let rows = serving(&[("a", "key-1")]);

        let first = reading.reload(&rows, &live, &rebuild).await;
        let second = reading.reload(&rows, &live, &rebuild).await;

        assert_eq!((first, second), (Reloaded::Off, Reloaded::Unchanged));
        assert_eq!(api_key(&live, "a"), None);
        assert_eq!(refused_for(&live, "file").await, None);
    }

    #[rstest]
    #[tokio::test]
    async fn a_read_that_finds_store_model_in_db_off_with_ui_settings_that_do_not_load_blames_them_and_stops()
     {
        let (live, mut reading) = booted(&Rows::default()).await;
        reading.switched_on = false;
        let rows = Rows {
            ui_settings: Ok(Some(
                r#"{"forward_client_headers_to_llm_api": ["not", "a", "flag"]}"#,
            )),
            ..serving(&[("a", "key-1")])
        };

        let first = reading.reload(&rows, &live, &rebuild).await;
        let second = reading.reload(&rows, &live, &rebuild).await;

        let request = Request::post("/v1/messages")
            .header("authorization", "Bearer gateway-key")
            .body(Body::from(
                r#"{"model":"file","max_tokens":8,"messages":[]}"#,
            ))
            .unwrap();
        let admit = live.current().admit.clone().unwrap();
        let over = admit
            .admit(request)
            .await
            .err()
            .map(|(_, reason)| String::from(reason.over));
        assert_eq!(
            (first, second, over.as_deref()),
            (Reloaded::Off, Reloaded::Off, Some("ui_settings"))
        );
    }

    #[rstest]
    #[case::a_guardrail_turned_on(Ok(NONE), Ok(GUARDED), Reloaded::Swapped, Some("settings"))]
    #[case::a_policy_attached(Ok(NONE), Ok(ATTACHED), Reloaded::Swapped, Some("settings"))]
    #[case::the_guardrail_turned_off(Ok(GUARDED), Ok(NONE), Reloaded::Swapped, None)]
    #[case::the_same_objects(Ok(GUARDED), Ok(GUARDED), Reloaded::Unchanged, Some("settings"))]
    #[case::a_tool_policy_the_proxy_does_not_load_while_off(
        Ok(NONE),
        Ok(TOOLS),
        Reloaded::Unchanged,
        None
    )]
    #[case::a_model_cost_map_reload_scheduled(
        Ok(NONE),
        Ok(COST_MAP),
        Reloaded::Swapped,
        Some("settings")
    )]
    #[case::a_read_after_boot_could_not_read_them(Err(()), Ok(NONE), Reloaded::Swapped, None)]
    #[case::a_read_that_fails_keeps_python_answering(
        Err(()),
        Err(()),
        Reloaded::Unread,
        Some("settings")
    )]
    #[case::a_read_that_fails_keeps_the_guardrail(
        Ok(GUARDED),
        Err(()),
        Reloaded::Unread,
        Some("settings")
    )]
    #[tokio::test]
    async fn with_store_model_in_db_off_a_read_follows_the_stored_guardrails_and_policies(
        #[case] at_boot: Result<StoredObjects, ()>,
        #[case] now: Result<StoredObjects, ()>,
        #[case] reloaded: Reloaded,
        #[case] refused: Option<&str>,
    ) {
        let (live, mut reading) = booted_off(&off_rows(at_boot)).await;

        let read = reading.reload(&off_rows(now), &live, &rebuild).await;

        assert_eq!(
            (read, refused_for(&live, "file").await),
            (reloaded, refused)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn with_store_model_in_db_off_a_read_serves_no_stored_model() {
        let (live, mut reading) = booted_off(&off_rows(Ok(NONE))).await;
        let rows = Rows {
            objects: Ok(GUARDED),
            ..serving(&[("a", "key-1")])
        };

        let read = reading.reload(&rows, &live, &rebuild).await;

        assert_eq!((read, api_key(&live, "a")), (Reloaded::Swapped, None));
    }

    fn with_window(seconds: &str) -> Rows {
        Rows {
            settings: Some(vec![setting(
                "environment_variables",
                &format!(r#"{{"LITELLM_RATE_LIMIT_WINDOW_SIZE": "{seconds}"}}"#),
            )]),
            ..serving(&[("a", "key-1")])
        }
    }

    #[rstest]
    #[tokio::test]
    async fn a_changed_stored_variable_reaches_the_key_limiter_on_the_next_swap() {
        let (live, mut reading) = booted(&with_window("60")).await;
        let before = live.current().state.key_limiter.window_size();

        let reloaded = reading.reload(&with_window("3600"), &live, &rebuild).await;

        assert_eq!(
            (
                before,
                reloaded,
                live.current().state.key_limiter.window_size()
            ),
            (60, Reloaded::Swapped, 3600)
        );
    }

    #[rstest]
    #[case::the_models_cannot_be_read(Rows { models: None, ..serving(&[]) })]
    #[case::the_credentials_cannot_be_read(Rows { credentials: None, ..serving(&[]) })]
    #[case::the_stored_objects_cannot_be_read(Rows { objects: Err(()), ..guarded(serving(&[])) })]
    #[tokio::test]
    async fn a_read_that_fails_keeps_serving_every_model(#[case] now: Rows) {
        let (live, mut reading) = booted(&serving(&[("a", "key-1")])).await;
        let before = live.current();

        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(reloaded, Reloaded::Unread);
        assert!(Arc::ptr_eq(&before, &live.current()));
        assert_eq!(refused_for(&live, "a").await, None);
    }

    #[rstest]
    #[tokio::test]
    async fn a_read_whose_settings_cannot_be_read_adds_and_updates_models_but_removes_none() {
        let (live, mut reading) = booted(&serving(&[("a", "key-1"), ("b", "key-1")])).await;
        let now = Rows {
            settings: None,
            ..serving(&[("b", "key-2"), ("c", "key-1")])
        };

        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(reloaded, Reloaded::Swapped);
        assert_eq!(
            [
                refused_for(&live, "a").await,
                refused_for(&live, "b").await,
                refused_for(&live, "c").await
            ],
            [None, None, None]
        );
        assert_eq!(api_key(&live, "b").as_deref(), Some("key-2"));
    }

    #[rstest]
    #[case::the_database_still_cannot_be_read(
        Rows::default(),
        Reloaded::Unread,
        Some("db_config_not_loaded")
    )]
    #[case::the_database_can_be_read_again(serving(&[("a", "key-1")]), Reloaded::Swapped, None)]
    #[case::the_database_holds_nothing(serving(&[]), Reloaded::Swapped, None)]
    #[tokio::test]
    async fn the_first_read_that_loads_lifts_db_config_not_loaded(
        #[case] now: Rows,
        #[case] expected: Reloaded,
        #[case] refused: Option<&str>,
    ) {
        let (live, mut reading) = booted(&Rows::default()).await;
        let before = refused_for(&live, "file").await;

        let reloaded = reading.reload(&now, &live, &rebuild).await;

        assert_eq!(
            (before, reloaded, refused_for(&live, "file").await),
            (Some("db_config_not_loaded"), expected, refused)
        );
    }

    /// Stored settings rows holding `router_settings` and `environment_variables` as JSON.
    fn settings(router: &str, variables: &str) -> SettingsRows {
        stored::settings_rows(
            &[
                setting("router_settings", router),
                setting("environment_variables", variables),
            ],
            None,
        )
    }

    fn boot_settings() -> SettingsRows {
        settings(
            r#"{"redis_host": "boot-redis", "num_retries": 1}"#,
            r#"{"DATABASE_URL": "postgresql://boot", "OTHER": "boot"}"#,
        )
    }

    async fn booted_with(settings: SettingsRows) -> Reading {
        let mut reading = booted(&serving(&[])).await.1;
        reading.booted = booted_document(
            &reading.document,
            Some(&Fetched {
                settings,
                ..Fetched::default()
            }),
        );
        reading
    }

    #[rstest]
    #[case::nothing_changed(boot_settings(), &[])]
    #[case::a_setting_no_kept_part_reads(
        settings(
            r#"{"redis_host": "boot-redis", "num_retries": 3}"#,
            r#"{"DATABASE_URL": "postgresql://boot", "OTHER": "changed"}"#,
        ),
        &[]
    )]
    #[case::the_router_redis(
        settings(
            r#"{"redis_host": "other-redis", "num_retries": 1}"#,
            r#"{"DATABASE_URL": "postgresql://boot", "OTHER": "boot"}"#,
        ),
        &["router_settings.redis_host"]
    )]
    #[case::the_database_url_and_a_redis_variable_added(
        settings(
            r#"{"redis_host": "boot-redis", "num_retries": 1}"#,
            r#"{"DATABASE_URL": "postgresql://other", "OTHER": "boot", "REDIS_PASSWORD": "new"}"#,
        ),
        &["environment_variables.DATABASE_URL", "environment_variables.REDIS_PASSWORD"]
    )]
    #[case::the_router_redis_removed(
        settings(
            r#"{"num_retries": 1}"#,
            r#"{"DATABASE_URL": "postgresql://boot", "OTHER": "boot"}"#,
        ),
        &["router_settings.redis_host"]
    )]
    #[tokio::test]
    async fn a_read_warns_about_each_stored_setting_a_kept_part_reads_that_differs_from_boot(
        #[case] now: SettingsRows,
        #[case] warned: &[&str],
    ) {
        let reading = booted_with(boot_settings()).await;

        assert_eq!(reading.warn_restart_only(&now), warned);
    }

    #[rstest]
    #[tokio::test]
    async fn a_setting_that_goes_back_to_its_boot_value_stops_the_warning() {
        let reading = booted_with(boot_settings()).await;
        let changed = settings(
            r#"{"redis_host": "other-redis", "num_retries": 1}"#,
            r#"{"DATABASE_URL": "postgresql://boot", "OTHER": "boot"}"#,
        );

        let warned = [
            reading.warn_restart_only(&changed),
            reading.warn_restart_only(&changed),
            reading.warn_restart_only(&boot_settings()),
        ];

        assert_eq!(
            warned,
            [
                vec!["router_settings.redis_host".to_owned()],
                vec!["router_settings.redis_host".to_owned()],
                vec![],
            ]
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_stored_setting_the_file_sets_never_warns() {
        let mut reading = booted_with(SettingsRows::default()).await;
        let file = "general_settings:\n  database_url: postgresql://file\n";
        let mut path = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        path.write_all(file.as_bytes()).unwrap();
        reading.document = Document::read(path.path()).unwrap();
        reading.booted = booted_document(&reading.document, None);
        let now = stored::settings_rows(
            &[setting(
                "general_settings",
                r#"{"database_url": "postgresql://stored"}"#,
            )],
            None,
        );

        assert_eq!(reading.warn_restart_only(&now), Vec::<String>::new());
    }

    #[rstest]
    #[case::neither("model_list: []\n", None, 30)]
    #[case::the_config(
        "general_settings:\n  proxy_config_reload_interval_seconds: 5\n",
        None,
        5
    )]
    #[case::the_variable("model_list: []\n", Some("7"), 7)]
    #[case::the_config_over_the_variable(
        "general_settings:\n  proxy_config_reload_interval_seconds: 5\n",
        Some("7"),
        5
    )]
    #[case::a_config_value_that_is_not_positive(
        "general_settings:\n  proxy_config_reload_interval_seconds: 0\n",
        Some("7"),
        30
    )]
    #[case::a_variable_that_is_not_positive("model_list: []\n", Some("-5"), 30)]
    #[case::a_variable_that_is_no_integer("model_list: []\n", Some("soon"), 30)]
    fn the_stored_config_is_read_again_on_the_interval_the_config_or_its_variable_sets(
        #[case] yaml: &str,
        #[case] variable: Option<&str>,
        #[case] every: u64,
    ) {
        let lookup = |name: &str| {
            (name == "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS")
                .then_some(variable)
                .flatten()
                .map(str::to_owned)
        };
        let config = Config::from_yaml(yaml).unwrap().with_environment(&lookup);

        assert_eq!(reload_every(&config), Duration::from_secs(every));
    }

    #[rstest]
    #[tokio::test]
    async fn stopping_the_poller_ends_it_even_while_a_read_waits_on_the_database() {
        let config = Config::from_yaml(
            "general_settings:\n  database_url: postgresql://user:password@127.0.0.1:9/litellm\n",
        )
        .unwrap();
        let resources = crate::Resources::build(&config).unwrap();
        let (pools, database) = crate::db::connect(&config, &resources.secrets)
            .await
            .unwrap()
            .pools()
            .unwrap();
        let (live, reading) = booted(&Rows::default()).await;
        let before = live.current();
        let source = Source {
            reading,
            database,
            pools,
        };
        let poller = source.reload_on(Duration::from_millis(10), live.clone(), rebuild);
        tokio::time::sleep(Duration::from_millis(50)).await;

        let stopped = tokio::time::timeout(Duration::from_secs(5), poller.stop()).await;

        assert!(stopped.is_ok());
        assert!(Arc::ptr_eq(&before, &live.current()));
    }

    /// `rows` whose model read takes a while, counting how many reads are inside it at once.
    struct Slow {
        rows: Rows,
        inside: std::sync::atomic::AtomicUsize,
        most: std::sync::atomic::AtomicUsize,
    }

    impl StoredRows for Slow {
        async fn find_settings(
            &self,
        ) -> Result<Vec<litellm_repositories::ConfigParam>, litellm_db::Error> {
            self.rows.find_settings().await
        }

        async fn find_models(
            &self,
        ) -> Result<Vec<litellm_repositories::ProxyModel>, litellm_db::Error> {
            use std::sync::atomic::Ordering;
            let now = self.inside.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(20)).await;
            self.inside.fetch_sub(1, Ordering::SeqCst);
            self.rows.find_models().await
        }

        async fn find_credentials(
            &self,
        ) -> Result<Vec<litellm_repositories::Credential>, litellm_db::Error> {
            self.rows.find_credentials().await
        }

        async fn find_ui_settings(
            &self,
        ) -> Result<Option<litellm_repositories::RawJson>, litellm_db::Error> {
            self.rows.find_ui_settings().await
        }

        async fn find_objects(
            &self,
        ) -> Result<litellm_repositories::StoredObjects, litellm_db::Error> {
            self.rows.find_objects().await
        }
    }

    #[rstest]
    #[tokio::test]
    async fn the_poll_and_a_redis_change_never_read_at_once_and_agree_on_what_is_served() {
        let (live, reading) = booted(&serving(&[("a", "key-1")])).await;
        let reloader = Reloader {
            reading: Mutex::new(reading),
            rows: Slow {
                rows: serving(&[("a", "key-2")]),
                inside: Default::default(),
                most: Default::default(),
            },
            live: live.clone(),
            rebuild,
        };

        let (polled, heard) = tokio::join!(reloader.reload(), reloader.reload());

        assert_eq!(
            reloader.rows.most.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert_eq!((polled, heard), (Reloaded::Swapped, Reloaded::Unchanged));
        assert_eq!(api_key(&live, "a").as_deref(), Some("key-2"));
    }
}
