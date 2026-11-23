use std::collections::BTreeSet;

use super::matcher::{Attachment, MatchedVia};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matched {
    pub attachment: Attachment,
    pub via: MatchedVia,
}

/// Global 0, then the most specific dimension the attachment names (teams 1, keys 2, tags 3,
/// models 4) and how many dimensions it names.
fn specificity(attachment: &Attachment) -> (u8, usize) {
    if attachment.global {
        return (0, 0);
    }
    let dimensions: Vec<u8> = [
        (!attachment.teams.is_empty(), 1),
        (!attachment.keys.is_empty(), 2),
        (!attachment.tags.is_empty(), 3),
        (!attachment.models.is_empty(), 4),
    ]
    .into_iter()
    .filter_map(|(named, rank)| named.then_some(rank))
    .collect();
    (
        dimensions.iter().copied().max().unwrap_or(0),
        dimensions.len(),
    )
}

/// Attachments with a priority come first by ascending priority, the others by ascending
/// specificity; sorting is stable.
fn sort_key(attachment: &Attachment) -> (u8, i32, u8, usize) {
    let (rank, count) = specificity(attachment);
    match attachment.priority {
        Some(priority) => (0, priority, rank, count),
        None => (1, 0, rank, count),
    }
}

/// The order policies apply in. Default attachments count only when no other attachment matched;
/// a policy that several attachments name keeps its first place.
pub fn order_attachments(matched: Vec<Matched>) -> Vec<Matched> {
    let any_regular = matched.iter().any(|m| !m.attachment.is_default);
    let mut chosen: Vec<Matched> = matched
        .into_iter()
        .filter(|m| m.attachment.is_default != any_regular)
        .collect();
    chosen.sort_by_key(|m| sort_key(&m.attachment));
    let mut seen = BTreeSet::new();
    chosen.retain(|m| seen.insert(m.attachment.policy.clone()));
    chosen
}
