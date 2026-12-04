//! Edits of the settings files of other tools (`~/.claude/settings.json`,
//! `~/.codex/config.toml`) that `configure` and `up` make and `unconfigure` and `down` undo.

pub mod claude;
pub mod codex;
pub mod pi;
pub mod undo;

use std::path::{Path, PathBuf};

use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use serde_json::value::{RawValue, to_raw_value};
use sha2::{Digest, Sha256};

use undo::{KeyBefore, Touched};

#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error("{path} is not valid: {reason}")]
    Invalid { path: PathBuf, reason: String },
    #[error("cannot write {path}: {kind}")]
    Io {
        path: PathBuf,
        kind: std::io::ErrorKind,
    },
    #[error("the undo record is not usable: {0}")]
    Undo(String),
}

pub fn io_error(path: &Path, error: &std::io::Error) -> SettingsError {
    SettingsError::Io {
        path: path.to_owned(),
        kind: error.kind(),
    }
}

/// A JSON object that keeps the order of its keys and the exact text of its values.
#[derive(Debug, Default)]
pub struct OrderedObject(Vec<(String, Box<RawValue>)>);

impl<'de> Deserialize<'de> for OrderedObject {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Entries;
        impl<'de> Visitor<'de> for Entries {
            type Value = OrderedObject;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<OrderedObject, A::Error> {
                let mut entries = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    entries.push((key, map.next_value::<Box<RawValue>>()?));
                }
                Ok(OrderedObject(entries))
            }
        }
        deserializer.deserialize_map(Entries)
    }
}

impl Serialize for OrderedObject {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in &self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

/// The canonical text of a JSON value, for comparing "the value we wrote" with "the value there".
pub fn digest_of(value: &Value) -> String {
    hex::encode(Sha256::digest(value.to_string()))
}

impl OrderedObject {
    fn position(&self, key: &str) -> Option<usize> {
        self.0.iter().position(|(k, _)| k == key)
    }
}

/// A settings document: an ordered top level object.
pub struct JsonDoc {
    top: OrderedObject,
}

impl JsonDoc {
    /// An empty text is an empty object; anything else must be a JSON object.
    pub fn parse(path: &Path, text: &str) -> Result<JsonDoc, SettingsError> {
        if text.trim().is_empty() {
            return Ok(JsonDoc {
                top: OrderedObject::default(),
            });
        }
        serde_json::from_str(text)
            .map(|top| JsonDoc { top })
            .map_err(|e| SettingsError::Invalid {
                path: path.to_owned(),
                reason: format!("not a JSON object ({e})"),
            })
    }

    pub fn render(&self) -> Result<String, SettingsError> {
        serde_json::to_string_pretty(&self.top)
            .map(|mut text| {
                text.push('\n');
                text
            })
            .map_err(|e| SettingsError::Undo(e.to_string()))
    }

    pub fn is_empty(&self) -> bool {
        self.top.0.is_empty()
    }

    pub fn get(&self, path: &[String]) -> Option<Value> {
        get_in(&self.top, path)
    }

    pub fn set(&mut self, path: &[String], value: &Value) -> Result<(), SettingsError> {
        set_in(&mut self.top, path, value)
    }

    pub fn remove(&mut self, path: &[String]) -> Result<(), SettingsError> {
        remove_in(&mut self.top, path)
    }
}

fn nested(raw: &RawValue) -> Option<OrderedObject> {
    serde_json::from_str(raw.get()).ok()
}

fn get_in(object: &OrderedObject, path: &[String]) -> Option<Value> {
    let (first, rest) = path.split_first()?;
    let (_, raw) = object.0.get(object.position(first)?)?;
    if rest.is_empty() {
        serde_json::from_str(raw.get()).ok()
    } else {
        get_in(&nested(raw)?, rest)
    }
}

fn raw_of(value: &Value) -> Result<Box<RawValue>, SettingsError> {
    to_raw_value(value).map_err(|e| SettingsError::Undo(e.to_string()))
}

fn set_in(object: &mut OrderedObject, path: &[String], value: &Value) -> Result<(), SettingsError> {
    let Some((first, rest)) = path.split_first() else {
        return Ok(());
    };
    let new_raw = if rest.is_empty() {
        raw_of(value)?
    } else {
        let mut child = object
            .position(first)
            .and_then(|i| object.0.get(i))
            .and_then(|(_, raw)| nested(raw))
            .unwrap_or_default();
        set_in(&mut child, rest, value)?;
        serde_json::value::to_raw_value(&child).map_err(|e| SettingsError::Undo(e.to_string()))?
    };
    match object.position(first) {
        Some(i) => {
            if let Some(slot) = object.0.get_mut(i) {
                slot.1 = new_raw;
            }
        }
        None => object.0.push((first.clone(), new_raw)),
    }
    Ok(())
}

fn remove_in(object: &mut OrderedObject, path: &[String]) -> Result<(), SettingsError> {
    let Some((first, rest)) = path.split_first() else {
        return Ok(());
    };
    let Some(index) = object.position(first) else {
        return Ok(());
    };
    if rest.is_empty() {
        object.0.remove(index);
        return Ok(());
    }
    let Some(mut child) = object.0.get(index).and_then(|(_, raw)| nested(raw)) else {
        return Ok(());
    };
    remove_in(&mut child, rest)?;
    if child.0.is_empty() {
        object.0.remove(index);
    } else if let Some(slot) = object.0.get_mut(index) {
        slot.1 = serde_json::value::to_raw_value(&child)
            .map_err(|e| SettingsError::Undo(e.to_string()))?;
    }
    Ok(())
}

/// One edit: the key path, the value to write, and whether the previous value is a secret that
/// must stay out of the undo record.
pub struct Update {
    pub path: Vec<String>,
    pub value: Value,
    pub secret: bool,
}

pub fn key(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|p| (*p).to_owned()).collect()
}

/// Applies `updates`. The previous value of a key that an earlier record already covers stays as
/// that record had it, so repeating `configure` never replaces the original with our own value.
pub fn apply_json(
    doc: &mut JsonDoc,
    earlier: Option<&undo::UndoRecord>,
    updates: &[Update],
) -> Result<Vec<Touched>, SettingsError> {
    let mut touched = Vec::new();
    for update in updates {
        let before = match earlier
            .and_then(|record| record.touched.iter().find(|t| t.path == update.path))
        {
            Some(known) => known.before.clone(),
            None => match doc.get(&update.path) {
                None => KeyBefore::Absent,
                Some(_) if update.secret => KeyBefore::InBackup,
                Some(value) => KeyBefore::Value(value),
            },
        };
        doc.set(&update.path, &update.value)?;
        touched.push(Touched {
            path: update.path.clone(),
            before,
            written_digest: digest_of(&update.value),
        });
    }
    Ok(touched)
}

/// Puts the touched keys back. A key whose current value is no longer the one we wrote (the
/// user changed it since) is left alone; its path is returned so the caller can say so.
pub fn restore_json(
    doc: &mut JsonDoc,
    record: &undo::UndoRecord,
    backup: &JsonDoc,
) -> Result<Vec<String>, SettingsError> {
    let mut kept = Vec::new();
    for touched in &record.touched {
        let current_matches = doc
            .get(&touched.path)
            .is_some_and(|v| digest_of(&v) == touched.written_digest);
        if !current_matches {
            kept.push(touched.path.join("."));
            continue;
        }
        match &touched.before {
            KeyBefore::Absent => doc.remove(&touched.path)?,
            KeyBefore::Value(value) => doc.set(&touched.path, value)?,
            KeyBefore::InBackup => match backup.get(&touched.path) {
                Some(value) => doc.set(&touched.path, &value)?,
                None => doc.remove(&touched.path)?,
            },
        }
    }
    Ok(kept)
}
