//! Request tag admission (design §6.1 "Tag 可信性"; plan Task 5).

use std::collections::BTreeSet;

/// `|` joins the parts of a budget-account canonical text (`limits::account::derived_id`), so a
/// tag name containing it could alias another account.
const ACCOUNT_ID_JOINER: char = '|';

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TagNameError {
    #[error("tag name is empty")]
    Empty,
    #[error("tag name must not contain `|`")]
    ContainsPipe,
}

pub fn validate_tag_name(name: &str) -> Result<(), TagNameError> {
    if name.is_empty() {
        return Err(TagNameError::Empty);
    }
    if name.contains(ACCOUNT_ID_JOINER) {
        return Err(TagNameError::ContainsPipe);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TagCheck {
    /// The effective tags: sorted, deduplicated.
    Accept(Vec<String>),
    Reject {
        tag: String,
    },
}

/// Each requested tag, without its `&` prefix, must be a valid name inside `allowed`. A `!tag`
/// is exempt from the check and never joins the effective tags (nor any budget). Default tags
/// join the result and must be valid names.
pub fn check_request_tags(
    requested: &[String],
    allowed: &BTreeSet<String>,
    default_tags: &[String],
) -> TagCheck {
    let mut effective = BTreeSet::new();
    for tag in requested {
        if tag.starts_with('!') {
            continue;
        }
        let name = tag.strip_prefix('&').unwrap_or(tag);
        if validate_tag_name(name).is_err() || !allowed.contains(name) {
            return TagCheck::Reject { tag: tag.clone() };
        }
        effective.insert(name.to_owned());
    }
    for tag in default_tags {
        if validate_tag_name(tag).is_err() {
            return TagCheck::Reject { tag: tag.clone() };
        }
        effective.insert(tag.clone());
    }
    TagCheck::Accept(effective.into_iter().collect())
}
