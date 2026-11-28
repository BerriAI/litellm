#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleMessage {
    pub role: Role,
    pub content: String,
}

const MARKERS: [(&str, Role); 3] = [
    ("System:", Role::System),
    ("User:", Role::User),
    ("Assistant:", Role::Assistant),
];

fn marker(line: &str) -> Option<(Role, &str)> {
    MARKERS
        .iter()
        .find_map(|(prefix, role)| line.strip_prefix(prefix).map(|rest| (*role, rest)))
}

fn message(role: Role, lines: &[&str]) -> RoleMessage {
    RoleMessage {
        role,
        content: lines.join("\n").trim().to_owned(),
    }
}

/// Splits rendered text at lines that start (after trimming) with `System:`, `User:` or
/// `Assistant:`; text before the first marker is a user message. Follows the reference
/// `_convert_to_messages` line by line: a message that is closed by a following marker is kept
/// even when empty, the last one only when it has text, and text that yields no message at all
/// becomes one user message.
pub fn split_roles(rendered: &str) -> Vec<RoleMessage> {
    let content = rendered.trim();
    let mut messages = Vec::new();
    let mut current: Option<(Role, Vec<&str>)> = None;
    for raw in content.split('\n') {
        let line = raw.trim();
        if let Some((role, rest)) = marker(line) {
            if let Some((open, lines)) = current.take() {
                messages.push(message(open, &lines));
            }
            current = Some((role, vec![rest.trim()]));
        } else if let Some((_, lines)) = current.as_mut() {
            lines.push(line);
        } else {
            current = Some((Role::User, vec![line]));
        }
    }
    if let Some((role, lines)) = current {
        let last = message(role, &lines);
        if !last.content.is_empty() {
            messages.push(last);
        }
    }
    if messages.is_empty() && !content.is_empty() {
        messages.push(RoleMessage {
            role: Role::User,
            content: content.to_owned(),
        });
    }
    messages
}

/// Whether `value`, when put into a template, could start a line that the split reads as a role
/// marker: any of its lines starts with one after trimming.
pub fn role_marker_in_value(value: &str) -> bool {
    value.split('\n').any(|line| marker(line.trim()).is_some())
}

/// Whether any text inside `variables` (at any depth) could start a line that the split reads as a
/// role marker, so a caller cannot forge a system or assistant message through a variable.
pub fn variables_forge_roles(variables: &serde_json::Value) -> bool {
    match variables {
        serde_json::Value::String(text) => role_marker_in_value(text),
        serde_json::Value::Array(items) => items.iter().any(variables_forge_roles),
        serde_json::Value::Object(fields) => fields.values().any(variables_forge_roles),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            false
        }
    }
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}
