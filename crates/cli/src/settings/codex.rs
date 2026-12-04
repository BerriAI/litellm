use serde_json::Value;
use toml_edit::{DocumentMut, Item, Table, value};

use super::SettingsError;
use super::undo::{KeyBefore, Touched, UndoRecord};

const PROVIDER: &str = "litellm";

/// What the gateway puts into Codex's `config.toml`. The key is not written: the provider names
/// the environment variable the user's shell provides it in.
pub struct CodexPatch {
    pub base_url: String,
    pub env_key: String,
    /// The command of a `hooks.Stop` entry to install. A config that already declares `hooks`
    /// keeps its own and nothing is added.
    pub stop_hook_command: Option<String>,
}

fn hook_path() -> Vec<String> {
    vec!["hooks".to_owned(), "Stop".to_owned()]
}

/// Whether the config text declares `hooks` in any form (`[hooks]`, `hooks.Stop = ...`,
/// `[[hooks.Stop]]`). Codex takes a `hooks.Stop` given on the command line as a replacement of the
/// whole list, so a user's own hooks must win over ours. Text that does not parse declares nothing
/// we can see: Codex reports its own TOML failure at launch.
pub fn declares_hooks(text: &str) -> bool {
    text.parse::<DocumentMut>()
        .is_ok_and(|doc| doc.contains_key("hooks"))
}

/// The `hooks.Stop` value of the config text as canonical JSON, so that what we wrote is compared
/// with what is there by meaning and not by formatting.
fn stop_hook_digest(text: &str) -> Option<String> {
    let table: toml::Table = toml::from_str(text).ok()?;
    let stop = table.get("hooks")?.get("Stop")?;
    serde_json::to_string(stop)
        .ok()
        .map(|json| digest_of_text(&json))
}

fn stop_hook_item(command: &str) -> Result<Item, SettingsError> {
    let quoted = serde_json::to_string(command).map_err(invalid)?;
    let doc: DocumentMut =
        format!("value = [{{ hooks = [{{ type = \"command\", command = {quoted} }}] }}]")
            .parse()
            .map_err(invalid)?;
    doc.get("value")
        .cloned()
        .ok_or_else(|| invalid("the Stop hook did not render"))
}

fn leaf_updates(patch: &CodexPatch) -> Vec<(Vec<String>, String)> {
    let provider = |leaf: &str| {
        vec![
            "model_providers".to_owned(),
            PROVIDER.to_owned(),
            leaf.to_owned(),
        ]
    };
    vec![
        (vec!["model_provider".to_owned()], PROVIDER.to_owned()),
        (provider("name"), "LiteLLM gateway".to_owned()),
        (provider("base_url"), patch.base_url.clone()),
        (provider("env_key"), patch.env_key.clone()),
        (provider("wire_api"), "responses".to_owned()),
    ]
}

fn invalid(reason: impl std::fmt::Display) -> SettingsError {
    SettingsError::Invalid {
        path: "config.toml".into(),
        reason: reason.to_string(),
    }
}

fn leaf<'a>(doc: &'a DocumentMut, path: &[String]) -> Option<&'a Item> {
    let mut item = doc.as_item();
    for part in path {
        item = item.as_table_like()?.get(part)?;
    }
    Some(item)
}

fn set_leaf(doc: &mut DocumentMut, path: &[String], text: &str) -> Result<(), SettingsError> {
    set_item(doc, path, value(text))
}

fn set_item(doc: &mut DocumentMut, path: &[String], item: Item) -> Result<(), SettingsError> {
    let (last, parents) = path.split_last().ok_or_else(|| invalid("empty path"))?;
    let mut table = doc.as_table_mut();
    for part in parents {
        let entry = table
            .entry(part)
            .or_insert_with(|| Item::Table(Table::new()));
        table = entry
            .as_table_mut()
            .ok_or_else(|| invalid(format!("`{part}` is not a table")))?;
    }
    table.insert(last, item);
    Ok(())
}

fn remove_leaf(doc: &mut DocumentMut, path: &[String]) {
    let Some((last, parents)) = path.split_last() else {
        return;
    };
    let mut table = doc.as_table_mut();
    for part in parents {
        match table.get_mut(part).and_then(Item::as_table_mut) {
            Some(next) => table = next,
            None => return,
        }
    }
    table.remove(last);
}

/// Removes tables the patch created and left empty.
fn prune(doc: &mut DocumentMut) {
    let emptied = doc
        .get("model_providers")
        .and_then(Item::as_table)
        .and_then(|providers| providers.get(PROVIDER))
        .and_then(Item::as_table)
        .is_some_and(Table::is_empty);
    if emptied && let Some(providers) = doc.get_mut("model_providers").and_then(Item::as_table_mut)
    {
        providers.remove(PROVIDER);
    }
    if doc
        .get("model_providers")
        .and_then(Item::as_table)
        .is_some_and(Table::is_empty)
    {
        doc.remove("model_providers");
    }
    if doc
        .get("hooks")
        .and_then(Item::as_table)
        .is_some_and(Table::is_empty)
    {
        doc.remove("hooks");
    }
}

fn digest_of_text(text: &str) -> String {
    super::digest_of(&Value::String(text.to_owned()))
}

/// `existing` config text with the provider written in. Comments, formatting and every other
/// table stay as they were (`toml_edit`).
pub fn edit(
    existing: &str,
    earlier: Option<&UndoRecord>,
    patch: &CodexPatch,
) -> Result<(String, Vec<Touched>), SettingsError> {
    let mut doc: DocumentMut = existing.parse().map_err(invalid)?;
    let mut touched = Vec::new();
    for (path, text) in leaf_updates(patch) {
        let before = match earlier.and_then(|r| r.touched.iter().find(|t| t.path == path)) {
            Some(known) => known.before.clone(),
            None => match leaf(&doc, &path).and_then(Item::as_str) {
                Some(old) => KeyBefore::Value(Value::String(old.to_owned())),
                None => KeyBefore::Absent,
            },
        };
        set_leaf(&mut doc, &path, &text)?;
        touched.push(Touched {
            path,
            before,
            written_digest: digest_of_text(&text),
        });
    }
    if let Some(command) = &patch.stop_hook_command {
        let path = hook_path();
        let ours_before = earlier.is_some_and(|r| r.touched.iter().any(|t| t.path == path));
        if ours_before || !doc.contains_key("hooks") {
            set_item(&mut doc, &path, stop_hook_item(command)?)?;
            let written = stop_hook_digest(&doc.to_string())
                .ok_or_else(|| invalid("the Stop hook did not render"))?;
            touched.push(Touched {
                path,
                before: KeyBefore::Absent,
                written_digest: written,
            });
        }
    }
    Ok((doc.to_string(), touched))
}

/// `current` config text with the touched keys put back; a key the user changed since stays.
pub fn unedit(current: &str, record: &UndoRecord) -> Result<(String, Vec<String>), SettingsError> {
    let mut doc: DocumentMut = current.parse().map_err(invalid)?;
    let mut kept = Vec::new();
    for touched in &record.touched {
        let now = if touched.path == hook_path() {
            stop_hook_digest(current)
        } else {
            leaf(&doc, &touched.path)
                .and_then(Item::as_str)
                .map(digest_of_text)
        };
        if now.as_deref() != Some(touched.written_digest.as_str()) {
            kept.push(touched.path.join("."));
            continue;
        }
        match &touched.before {
            KeyBefore::Value(Value::String(old)) => set_leaf(&mut doc, &touched.path, old)?,
            _ => remove_leaf(&mut doc, &touched.path),
        }
    }
    prune(&mut doc);
    Ok((doc.to_string(), kept))
}
