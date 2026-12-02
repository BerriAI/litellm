use std::path::Path;

use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::undo::{Touched, UndoRecord};
use super::{JsonDoc, SettingsError, Update, apply_json, key, restore_json};

/// What the gateway puts into Claude Code's settings.
pub struct ClaudePatch {
    pub base_url: String,
    pub token: SecretValue,
    /// The model (or router profile) Claude Code asks for, when one is chosen.
    pub model: Option<String>,
    /// The `statusLine` command (`litellm statusline --claude`), when it is wanted.
    pub statusline_command: Option<String>,
}

impl ClaudePatch {
    fn updates(&self) -> Vec<Update> {
        let mut updates = vec![
            Update {
                path: key(&["env", "ANTHROPIC_BASE_URL"]),
                value: json!(self.base_url),
                secret: false,
            },
            Update {
                path: key(&["env", "ANTHROPIC_AUTH_TOKEN"]),
                value: json!(self.token.expose()),
                secret: true,
            },
        ];
        if let Some(model) = &self.model {
            updates.push(Update {
                path: key(&["env", "ANTHROPIC_MODEL"]),
                value: json!(model),
                secret: false,
            });
        }
        if let Some(command) = &self.statusline_command {
            updates.push(Update {
                path: key(&["statusLine"]),
                value: json!({"type": "command", "command": command}),
                secret: false,
            });
        }
        updates
    }
}

/// `existing` settings text with the patch merged in. Only the keys the patch names change; every
/// other key keeps its place and value. Invalid JSON is an error and nothing is produced.
pub fn merge(
    path: &Path,
    existing: &str,
    earlier: Option<&UndoRecord>,
    patch: &ClaudePatch,
) -> Result<(String, Vec<Touched>), SettingsError> {
    let mut doc = JsonDoc::parse(path, existing)?;
    let touched = apply_json(&mut doc, earlier, &patch.updates())?;
    Ok((doc.render()?, touched))
}

/// `current` settings text with the touched keys put back from `record` and its backup text.
/// Returns the new text and the keys left alone because the user changed them since.
pub fn unmerge(
    path: &Path,
    current: &str,
    record: &UndoRecord,
    backup_text: &str,
) -> Result<(String, Vec<String>), SettingsError> {
    let mut doc = JsonDoc::parse(path, current)?;
    let backup = JsonDoc::parse(path, backup_text)?;
    let kept = restore_json(&mut doc, record, &backup)?;
    Ok((doc.render()?, kept))
}

/// The JSON value of a key in a settings text, for tests and for `up`.
pub fn read_key(path: &Path, text: &str, parts: &[&str]) -> Result<Option<Value>, SettingsError> {
    Ok(JsonDoc::parse(path, text)?.get(&key(parts)))
}
