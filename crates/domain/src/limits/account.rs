//! Deterministic ids for budget accounts and other derived rows (D4): a SHA-256 prefix shaped as a
//! UUIDv8, so the lock order of new period rows is known before they are inserted.

use jiff::civil::Date;
use sha2::{Digest, Sha256};

use super::{BudgetPeriod, LimitScope};

/// The natural key of a `budget_accounts` row.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccountKey {
    pub scope: LimitScope,
    pub period: BudgetPeriod,
    pub period_start: Date,
}

impl AccountKey {
    /// `{scope_kind}|{scope_id}|{resource_kind|-}|{resource_id|-}|{period}|{YYYY-MM-DD}`.
    pub fn canonical(&self) -> String {
        let (kind, id) = match &self.scope.resource {
            Some(resource) => (
                resource.kind().as_str().to_owned(),
                resource.id().to_string(),
            ),
            None => ("-".to_owned(), "-".to_owned()),
        };
        format!(
            "{}|{}|{kind}|{id}|{}|{}",
            self.scope.kind,
            self.scope.id,
            self.period.name(),
            self.period_start
        )
    }
}

/// The `budget_accounts.id` of `key`, as UUID bytes.
pub fn account_id(key: &AccountKey) -> [u8; 16] {
    digest_id(&key.canonical())
}

/// The same derivation for any `namespace|part|...` text, e.g. an idempotency key.
///
/// Parts are joined with `|`, so no part may contain `|` (tag names are validated to exclude it).
/// A namespace (`ptu`, `idempotency`, ...) must stay distinct from every `ScopeKind` name, because
/// `account_id` texts start with the scope kind and share this hash space.
pub fn derived_id(namespace: &str, parts: &[&str]) -> [u8; 16] {
    let text = std::iter::once(namespace)
        .chain(parts.iter().copied())
        .collect::<Vec<_>>()
        .join("|");
    digest_id(&text)
}

fn digest_id(text: &str) -> [u8; 16] {
    let hash: [u8; 32] = Sha256::digest(text.as_bytes()).into();
    let [
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        b6,
        b7,
        b8,
        b9,
        b10,
        b11,
        b12,
        b13,
        b14,
        b15,
        ..,
    ] = hash;
    // Version 8 (custom) in byte 6 and the RFC 4122 variant in byte 8.
    [
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        (b6 & 0x0f) | 0x80,
        b7,
        (b8 & 0x3f) | 0x80,
        b9,
        b10,
        b11,
        b12,
        b13,
        b14,
        b15,
    ]
}
