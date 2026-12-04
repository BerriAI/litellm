//! pi's `models.json`: the `litellm` provider entry a `litellm pi` run writes and takes out again.
//! pi ignores the base URL variables of the other tools, so a provider entry is the only way to
//! route it through the gateway. The entry names the key as `$LITELLM_PROXY_API_KEY`; the key
//! itself never reaches the file.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use super::undo::{ensure_writable, write_settings};
use super::{JsonDoc, SettingsError, digest_of, io_error, key};

pub const PROVIDER: &str = "litellm";
/// The variable the provider entry reads the key from; the launcher sets it for pi.
pub const KEY_VARIABLE: &str = "LITELLM_PROXY_API_KEY";

const LADDER_LEVELS: [&str; 4] = ["minimal", "low", "medium", "high"];
const OPT_IN_LEVELS: [&str; 2] = ["xhigh", "max"];
const REASONING_OFF_EFFORT: &str = "none";

/// One model of `GET /v1/models`, as far as pi's entry needs it.
pub struct PiModel {
    pub id: String,
    pub context_window: Option<u64>,
    pub max_tokens: Option<u64>,
    /// `None` when the gateway does not say which reasoning efforts the model takes.
    pub efforts: Option<Vec<String>>,
}

/// pi drops a level that maps to null and shows `xhigh` and `max` only when they are set.
fn thinking_level_map(efforts: &[String]) -> Value {
    let has = |level: &str| efforts.iter().any(|e| e == level);
    let mut map = Map::new();
    map.insert(
        "off".to_owned(),
        if has(REASONING_OFF_EFFORT) {
            json!(REASONING_OFF_EFFORT)
        } else {
            Value::Null
        },
    );
    for level in LADDER_LEVELS {
        map.insert(
            level.to_owned(),
            if has(level) {
                json!(level)
            } else {
                Value::Null
            },
        );
    }
    for level in OPT_IN_LEVELS {
        if has(level) {
            map.insert(level.to_owned(), json!(level));
        }
    }
    Value::Object(map)
}

fn model_entry(model: &PiModel) -> Value {
    let mut entry = Map::new();
    entry.insert("id".to_owned(), json!(model.id));
    if let Some(context) = model.context_window.filter(|n| *n > 0) {
        entry.insert("contextWindow".to_owned(), json!(context));
    }
    if let Some(output) = model.max_tokens.filter(|n| *n > 0) {
        entry.insert("maxTokens".to_owned(), json!(output));
    }
    if let Some(efforts) = model.efforts.as_deref().filter(|e| !e.is_empty()) {
        entry.insert("reasoning".to_owned(), json!(true));
        entry.insert("thinkingLevelMap".to_owned(), thinking_level_map(efforts));
        entry.insert("compat".to_owned(), json!({"supportsDeveloperRole": false}));
    }
    Value::Object(entry)
}

/// `openai-completions` is the one API shape every gateway model serves. The real context window
/// and output cap matter: pi otherwise assumes 128k and 16384. pi sniffs its compat flags from the
/// base URL, and one gateway URL fronts models of different capabilities, so the store and
/// long-cache flags are pinned off.
pub fn provider_block(base_url: &str, models: &[PiModel]) -> Value {
    json!({
        "baseUrl": format!("{}/v1", base_url.trim_end_matches('/')),
        "api": "openai-completions",
        "compat": {
            "supportsStore": false,
            "supportsLongCacheRetention": false,
            "sendSessionAffinityHeaders": true,
            "sessionAffinityFormat": "openrouter",
        },
        "apiKey": format!("${KEY_VARIABLE}"),
        "models": models.iter().map(model_entry).collect::<Vec<_>>(),
    })
}

/// `$PI_CODING_AGENT_DIR/models.json`, else `<home>/.pi/agent/models.json`.
pub fn models_json_path(agent_dir: Option<&str>, home: Option<&str>) -> Option<PathBuf> {
    match agent_dir {
        Some(dir) => Some(Path::new(dir).join("models.json")),
        None => home.map(|h| Path::new(h).join(".pi").join("agent").join("models.json")),
    }
}

fn entry_path() -> Vec<String> {
    key(&["providers", PROVIDER])
}

fn read_doc(path: &Path) -> Result<(JsonDoc, bool), SettingsError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok((JsonDoc::parse(path, &text)?, true)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Ok((JsonDoc::parse(path, "")?, false))
        }
        Err(e) => Err(io_error(path, &e)),
    }
}

/// What a run wrote, so that [`restore`] can put the file back.
pub struct Synced {
    path: PathBuf,
    file_existed: bool,
    before: Option<Value>,
    written_digest: String,
}

/// Replaces only the `litellm` provider entry, leaving the rest of the file as it was. A file
/// that is not a JSON object, or whose `providers` is not an object, is refused untouched.
pub fn sync(path: &Path, block: &Value) -> Result<Synced, SettingsError> {
    let (mut doc, file_existed) = read_doc(path)?;
    if doc
        .get(&key(&["providers"]))
        .is_some_and(|providers| !providers.is_object())
    {
        return Err(SettingsError::Invalid {
            path: path.to_owned(),
            reason: "`providers` is not an object; fix or move the file".to_owned(),
        });
    }
    let before = doc.get(&entry_path());
    doc.set(&entry_path(), block)?;
    ensure_writable(path)?;
    write_settings(path, &doc.render()?)?;
    Ok(Synced {
        path: path.to_owned(),
        file_existed,
        before,
        written_digest: digest_of(block),
    })
}

/// Puts the entry back as it was before [`sync`]. An entry the user changed since stays, and the
/// result says so (`false`). A file the run created is removed once nothing else is in it.
pub fn restore(synced: &Synced) -> Result<bool, SettingsError> {
    let (mut doc, exists) = read_doc(&synced.path)?;
    if !exists {
        return Ok(true);
    }
    let ours = doc
        .get(&entry_path())
        .is_some_and(|value| digest_of(&value) == synced.written_digest);
    if !ours {
        return Ok(false);
    }
    match &synced.before {
        Some(value) => doc.set(&entry_path(), value)?,
        None => doc.remove(&entry_path())?,
    }
    if !synced.file_existed && doc.is_empty() {
        return std::fs::remove_file(&synced.path)
            .map(|()| true)
            .map_err(|e| io_error(&synced.path, &e));
    }
    write_settings(&synced.path, &doc.render()?)?;
    Ok(true)
}
