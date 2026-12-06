//! Management use cases of content filter files (design §8.22.6): uploaded blocked-word and
//! category files, their validation, and the read-only files that ship with the gateway.
//!
//! The authorization target of a stored file is its row's `owner_org`, never the request. A file
//! the caller cannot read is `NotFound`, like one that does not exist. Uploaded files are JSON,
//! the format the content filter driver loads.

use std::sync::Arc;

use litellm_domain::authz::RoleScope;
use litellm_domain::ids::{ContentFilterListId, EventId, OrgId};
use litellm_ports::clock::IdGen;
use litellm_ports::guardrail::ContentFilterCatalog;
pub use litellm_ports::guardrail::{ContentFilterListRepo, ContentFilterListRow};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::admin::{
    Actor, GuardrailAdminError, Page, invalid, manageable, page_limit, readable, store_failure,
    target_of, valid_name, visibility, writable,
};
use crate::admin::tenancy::audit_entry;

pub const KIND_BLOCKED_WORDS: &str = "blocked_words";
pub const KIND_CATEGORY: &str = "category";
pub const MAX_CONTENT_BYTES: usize = 1_000_000;
const MAX_ENTRIES: usize = 10_000;
const MAX_REPORTED_ERRORS: usize = 100;
const ACTIONS: [&str; 2] = ["BLOCK", "MASK"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewContentFilterList {
    pub owner: Option<OrgId>,
    pub kind: String,
    pub name: String,
    pub content: String,
}

/// The verdict of a validation. `count` is the number of entries of a valid blocked-word file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListValidation {
    pub errors: Vec<String>,
    pub count: usize,
}

impl ListValidation {
    pub fn valid(&self) -> bool {
        self.errors.is_empty()
    }

    fn one(error: &str) -> ListValidation {
        ListValidation {
            errors: vec![error.to_owned()],
            count: 0,
        }
    }
}

fn check_entry(index: usize, entry: &Value, errors: &mut Vec<String>) {
    let Some(object) = entry.as_object() else {
        errors.push(format!("Entry {index}: must be an object"));
        return;
    };
    match object.get("keyword") {
        None => errors.push(format!("Entry {index}: missing 'keyword' field")),
        Some(Value::String(word)) if word.trim().is_empty() => {
            errors.push(format!("Entry {index}: 'keyword' must not be empty"));
        }
        Some(Value::String(_)) => {}
        Some(_) => errors.push(format!("Entry {index}: 'keyword' must be a string")),
    }
    match object.get("action") {
        None => errors.push(format!("Entry {index}: missing 'action' field")),
        Some(Value::String(action)) if ACTIONS.contains(&action.as_str()) => {}
        Some(_) => errors.push(format!("Entry {index}: action must be 'BLOCK' or 'MASK'")),
    }
    if object.get("description").is_some_and(|d| !d.is_string()) {
        errors.push(format!("Entry {index}: 'description' must be a string"));
    }
}

fn check_blocked_words(text: &str) -> ListValidation {
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return ListValidation::one("the file is not valid JSON");
    };
    let Some(entries) = value.get("blocked_words").and_then(Value::as_array) else {
        return ListValidation::one("the file must be an object with a 'blocked_words' list");
    };
    if entries.len() > MAX_ENTRIES {
        return ListValidation::one("the file has too many entries");
    }
    let mut errors = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        check_entry(index, entry, &mut errors);
        if errors.len() >= MAX_REPORTED_ERRORS {
            break;
        }
    }
    ListValidation {
        errors,
        count: entries.len(),
    }
}

pub struct ContentFilterLists<S> {
    store: S,
    catalog: Arc<dyn ContentFilterCatalog>,
    ids: Arc<dyn IdGen>,
}

impl<S: ContentFilterListRepo> ContentFilterLists<S> {
    pub fn new(store: S, catalog: Arc<dyn ContentFilterCatalog>, ids: Arc<dyn IdGen>) -> Self {
        Self {
            store,
            catalog,
            ids,
        }
    }

    fn audit(&self, actor: &Actor) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    async fn load(
        &self,
        id: ContentFilterListId,
    ) -> Result<ContentFilterListRow, GuardrailAdminError> {
        self.store
            .by_id(id)
            .await
            .map_err(store_failure)?
            .ok_or(GuardrailAdminError::NotFound)
    }

    fn check(
        &self,
        kind: &str,
        name: &str,
        text: &str,
    ) -> Result<ListValidation, GuardrailAdminError> {
        if text.len() > MAX_CONTENT_BYTES {
            return Err(invalid("content", "too_large"));
        }
        match kind {
            KIND_BLOCKED_WORDS => Ok(check_blocked_words(text)),
            KIND_CATEGORY => Ok(match self.catalog.check_category(name, text) {
                Ok(()) => ListValidation {
                    errors: Vec::new(),
                    count: 0,
                },
                Err(error) => ListValidation::one(&error),
            }),
            _ => Err(invalid("kind", "kind")),
        }
    }

    /// Whether the caller writes the files of the gateway or of one of its organizations. A write
    /// is decided grant by grant, not from the read scope: a platform viewer who is also an
    /// organization administrator writes that organization's files.
    fn can_write_any(&self, actor: &Actor) -> Result<(), GuardrailAdminError> {
        let platform = writable(actor, &target_of(None)).is_ok();
        let org = actor.subject.grants.iter().any(|grant| match grant.scope {
            RoleScope::Org(org) => writable(actor, &target_of(Some(org))).is_ok(),
            RoleScope::Platform | RoleScope::Team(_) | RoleScope::Project(_) => false,
        });
        (platform || org)
            .then_some(())
            .ok_or(GuardrailAdminError::Forbidden)
    }

    fn can_read_any(&self, actor: &Actor) -> Result<(), GuardrailAdminError> {
        let visible = visibility(actor);
        let platform = visible.platform && readable(actor, &target_of(None)).is_ok();
        let org = visible
            .orgs
            .iter()
            .any(|org| readable(actor, &target_of(Some(*org))).is_ok());
        (platform || org)
            .then_some(())
            .ok_or(GuardrailAdminError::Forbidden)
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<ContentFilterListId>,
        limit: Option<u32>,
    ) -> Result<Page<ContentFilterListRow, ContentFilterListId>, GuardrailAdminError> {
        let limit = page_limit(limit)?;
        let rows = self
            .store
            .page(&visibility(actor), after, limit)
            .await
            .map_err(store_failure)?;
        let next = (rows.len() == usize::try_from(limit).unwrap_or(usize::MAX))
            .then(|| rows.last().map(|row| row.id))
            .flatten();
        let items = rows
            .into_iter()
            .filter(|row| readable(actor, &target_of(row.owner_org)).is_ok())
            .collect();
        Ok(Page { items, next })
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: ContentFilterListId,
    ) -> Result<ContentFilterListRow, GuardrailAdminError> {
        let row = self.load(id).await?;
        readable(actor, &target_of(row.owner_org))?;
        Ok(row)
    }

    pub fn validate(
        &self,
        actor: &Actor,
        kind: &str,
        name: &str,
        text: &str,
    ) -> Result<ListValidation, GuardrailAdminError> {
        self.can_write_any(actor)?;
        self.check(kind, name, text)
    }

    pub async fn create(
        &self,
        actor: &Actor,
        req: NewContentFilterList,
    ) -> Result<ContentFilterListRow, GuardrailAdminError> {
        manageable(actor, req.owner)?;
        let name = valid_name(&req.name)?;
        let verdict = self.check(&req.kind, &name, &req.content)?;
        if !verdict.valid() {
            return Err(invalid("content", "content"));
        }
        let row = ContentFilterListRow {
            id: ContentFilterListId::new(self.ids.ulid()),
            owner_org: req.owner,
            kind: req.kind,
            name,
            sha256: hex::encode(Sha256::digest(req.content.as_bytes())),
            content: req.content.into_bytes(),
        };
        self.store
            .create_audited(&self.audit(actor), &row)
            .await
            .map_err(store_failure)?;
        Ok(row)
    }

    pub async fn delete(
        &self,
        actor: &Actor,
        id: ContentFilterListId,
    ) -> Result<(), GuardrailAdminError> {
        let row = self.load(id).await?;
        manageable(actor, row.owner_org)?;
        self.store
            .delete_audited(&self.audit(actor), &row)
            .await
            .map_err(store_failure)
    }

    pub fn builtin_categories(
        &self,
        actor: &Actor,
    ) -> Result<Vec<&'static str>, GuardrailAdminError> {
        self.can_read_any(actor)?;
        Ok(self.catalog.categories())
    }

    pub fn builtin_category(
        &self,
        actor: &Actor,
        name: &str,
    ) -> Result<&'static str, GuardrailAdminError> {
        self.can_read_any(actor)?;
        self.catalog
            .category(name)
            .ok_or(GuardrailAdminError::NotFound)
    }

    pub fn builtin_templates(
        &self,
        actor: &Actor,
    ) -> Result<Vec<&'static str>, GuardrailAdminError> {
        self.can_read_any(actor)?;
        Ok(self.catalog.templates())
    }

    pub fn builtin_template(
        &self,
        actor: &Actor,
        name: &str,
    ) -> Result<&'static str, GuardrailAdminError> {
        self.can_read_any(actor)?;
        self.catalog
            .template(name)
            .ok_or(GuardrailAdminError::NotFound)
    }

    pub fn major_airlines(&self, actor: &Actor) -> Result<&'static str, GuardrailAdminError> {
        self.can_read_any(actor)?;
        Ok(self.catalog.major_airlines())
    }
}
