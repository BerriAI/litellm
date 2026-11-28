//! The text a smart router classifies: the newest user turn (§8.24.2).

pub const DEFAULT_MAX_INPUT_CHARS: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: Option<Content>,
}

/// The text of the last user message, cut to `max_chars` characters keeping the beginning. A list
/// content contributes only its text parts, joined by a space. `None` when there is no user
/// message or it carries no text.
pub fn last_user_text(messages: &[Message], max_chars: usize) -> Option<String> {
    let message = messages.iter().rev().find(|m| m.role == Role::User)?;
    let text = match message.content.as_ref()? {
        Content::Text(text) => text.clone(),
        Content::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text(text) => Some(text.as_str()),
                ContentPart::Other => None,
            })
            .collect::<Vec<_>>()
            .join(" "),
    };
    if text.is_empty() {
        return None;
    }
    Some(text.chars().take(max_chars).collect())
}
