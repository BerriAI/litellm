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
    table.insert(last, value(text));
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
    if emptied {
        if let Some(providers) = doc.get_mut("model_providers").and_then(Item::as_table_mut) {
            providers.remove(PROVIDER);
        }
    }
    if doc
        .get("model_providers")
        .and_then(Item::as_table)
        .is_some_and(Table::is_empty)
    {
        doc.remove("model_providers");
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
    Ok((doc.to_string(), touched))
}

/// `current` config text with the touched keys put back; a key the user changed since stays.
pub fn unedit(current: &str, record: &UndoRecord) -> Result<(String, Vec<String>), SettingsError> {
    let mut doc: DocumentMut = current.parse().map_err(invalid)?;
    let mut kept = Vec::new();
    for touched in &record.touched {
        let now = leaf(&doc, &touched.path).and_then(Item::as_str);
        if now.map(digest_of_text).as_deref() != Some(touched.written_digest.as_str()) {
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
