//! Managed resources (design §8.18.7): the gateway id, ownership, placement and binding rules.

pub mod binding;
pub mod ownership;
pub mod placement;

use std::fmt;

use ulid::Ulid;

use crate::ids::IdError;

const INFIX: &str = "-lgw_";
const MAX_PREFIX: usize = 16;

/// A managed resource id, `<kind prefix>-lgw_<ULID>`. The ULID is random and the id says nothing
/// about any provider. Only the canonical spelling parses, so one resource has one id.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ManagedId(String);

impl ManagedId {
    pub fn generate(prefix: &str, ulid: Ulid) -> Result<ManagedId, IdError> {
        if !valid_prefix(prefix) {
            return Err(IdError::MissingPrefix {
                expected: "[a-z]{1,16}",
            });
        }
        Ok(ManagedId(format!("{prefix}{INFIX}{ulid}")))
    }

    pub fn parse(raw: &str) -> Result<ManagedId, IdError> {
        let (prefix, rest) = raw
            .split_once(INFIX)
            .ok_or(IdError::MissingPrefix { expected: "-lgw_" })?;
        if !valid_prefix(prefix) {
            return Err(IdError::MissingPrefix {
                expected: "[a-z]{1,16}",
            });
        }
        let ulid = Ulid::from_string(rest).map_err(|_| IdError::InvalidUlid)?;
        if ulid.to_string() != rest {
            return Err(IdError::InvalidUlid);
        }
        Ok(ManagedId(raw.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn prefix(&self) -> &str {
        self.0.split_once(INFIX).map_or("", |(prefix, _)| prefix)
    }
}

fn valid_prefix(prefix: &str) -> bool {
    !prefix.is_empty()
        && prefix.len() <= MAX_PREFIX
        && prefix.bytes().all(|b| b.is_ascii_lowercase())
}

impl fmt::Display for ManagedId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
