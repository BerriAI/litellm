//! Replay driver for recorded SCIM exchanges (plan E-T21-3, E-T28-3; live register G12).
//!
//! A batch is a directory of JSON files, one request and its expected reply each, replayed in
//! file-name order through a [`ScimTransport`]. Per vendor two directories sit under
//! `fixtures/scim`: `<vendor>_sample`, a checked-in batch written from the vendor's public
//! provisioning documentation, and `<vendor>_recorded`, the redacted capture of a real tenant
//! talking to a gateway. The sample is always replayed; a recording is replayed in addition when
//! its directory exists, so a missing tenant never turns the case into a skip.
//!
//! A file holds `method`, `path` (with query), an optional `body`, the expected `status` and an
//! optional `expect`, a subset the reply body must contain. `{user}`, `{group}` and `{last}` in
//! the path, the body and `expect` stand for the id the latest `POST /Users`, `POST /Groups` and
//! either of them returned.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use litellm_test_suite::{fixture_path, read_json};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Exchange {
    pub(crate) file: String,
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) body: Option<Value>,
    pub(crate) status: u16,
    pub(crate) expect: Option<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reply {
    pub(crate) status: u16,
    pub(crate) body: Option<Value>,
}

/// Where a batch is sent: the SCIM surface of one provider under one token.
pub(crate) trait ScimTransport {
    async fn send(&self, method: &str, path: &str, body: Option<&Value>) -> Reply;
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Batch {
    pub(crate) dir: PathBuf,
    pub(crate) exchanges: Vec<Exchange>,
}

impl Batch {
    pub(crate) fn load(dir: &Path) -> Batch {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        files.sort();
        let exchanges = files.iter().map(|file| exchange(file)).collect();
        Batch {
            dir: dir.to_owned(),
            exchanges,
        }
    }
}

fn exchange(file: &Path) -> Exchange {
    let json = read_json(file).unwrap();
    let text = |key: &str| {
        json[key]
            .as_str()
            .unwrap_or_else(|| panic!("{}: `{key}` is not a string", file.display()))
            .to_owned()
    };
    Exchange {
        file: file
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        method: text("method"),
        path: text("path"),
        body: json.get("body").cloned(),
        status: json["status"]
            .as_u64()
            .and_then(|status| u16::try_from(status).ok())
            .unwrap_or_else(|| panic!("{}: `status` is not a status code", file.display())),
        expect: json.get("expect").cloned(),
    }
}

/// The batches of `vendor`: its sample, then its recording when one is checked in.
pub(crate) fn batches(vendor: &str) -> Vec<Batch> {
    ["sample", "recorded"]
        .into_iter()
        .map(|kind| fixture_path(&format!("scim/{vendor}_{kind}")))
        .filter(|dir| dir.is_dir())
        .map(|dir| Batch::load(&dir))
        .collect()
}

/// Sends every exchange of `batch` and asserts status and body subset of each reply; returns the
/// number of exchanges replayed.
pub(crate) async fn replay<T: ScimTransport>(transport: &T, batch: &Batch) -> usize {
    let mut ids: BTreeMap<&str, String> = BTreeMap::new();
    for exchange in &batch.exchanges {
        let at = format!("{}/{}", batch.dir.display(), exchange.file);
        let path = fill(&exchange.path, &ids);
        let body = exchange.body.as_ref().map(|body| fill_json(body, &ids));
        let reply = transport.send(&exchange.method, &path, body.as_ref()).await;
        assert_eq!(
            reply.status, exchange.status,
            "{at}: {} {path} answered {:?}",
            exchange.method, reply.body
        );
        if let Some(expect) = &exchange.expect {
            let expect = fill_json(expect, &ids);
            let actual = reply.body.clone().unwrap_or(Value::Null);
            assert!(
                contains(&actual, &expect),
                "{at}: reply {actual} does not contain {expect}"
            );
        }
        let created = exchange.method == "POST" && reply.status == 201;
        let id = reply
            .body
            .as_ref()
            .and_then(|body| body["id"].as_str())
            .map(str::to_owned);
        if let (true, Some(id)) = (created, id) {
            let kind = if exchange.path.starts_with("/Groups") {
                "{group}"
            } else {
                "{user}"
            };
            ids.insert("{last}", id.clone());
            ids.insert(kind, id);
        }
    }
    batch.exchanges.len()
}

fn fill(text: &str, ids: &BTreeMap<&str, String>) -> String {
    ids.iter()
        .fold(text.to_owned(), |text, (name, id)| text.replace(name, id))
}

fn fill_json(value: &Value, ids: &BTreeMap<&str, String>) -> Value {
    match value {
        Value::String(text) => Value::String(fill(text, ids)),
        Value::Array(items) => Value::Array(items.iter().map(|v| fill_json(v, ids)).collect()),
        Value::Object(members) => Value::Object(
            members
                .iter()
                .map(|(key, v)| (key.clone(), fill_json(v, ids)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Whether `actual` holds everything `expected` names: objects by member, arrays by position and
/// length, scalars by equality.
fn contains(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Object(have), Value::Object(want)) => want
            .iter()
            .all(|(key, v)| have.get(key).is_some_and(|a| contains(a, v))),
        (Value::Array(have), Value::Array(want)) => {
            have.len() == want.len() && have.iter().zip(want).all(|(a, e)| contains(a, e))
        }
        (actual, expected) => actual == expected,
    }
}
