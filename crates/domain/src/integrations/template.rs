//! The only substitution a destination's header values allow: `{{secrets.NAME}}`, resolved from
//! the secrets of the destination's own credential. Nothing else is a variable, so an
//! environment variable or any other name is refused when the template is read.

const SECRET_PREFIX: &str = "secrets.";
const MAX_NAME_LEN: usize = 64;
const AUTH_SCHEMES: [&str; 5] = ["bearer", "basic", "token", "bot", "apikey"];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TemplateError {
    #[error("a placeholder is not closed")]
    Unclosed,
    #[error("only {{{{secrets.NAME}}}} is a variable")]
    UnknownVariable,
    #[error("a secret name is empty, too long or has characters beyond letters, digits and `_`")]
    BadName,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Part {
    Text(String),
    Secret(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Template {
    parts: Vec<Part>,
}

/// Letters, digits and `_`, 1 to 64 bytes: what a placeholder or a secret reference may name.
pub fn is_secret_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_LEN
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

impl Template {
    pub fn parse(text: &str) -> Result<Template, TemplateError> {
        let mut parts = Vec::new();
        let mut rest = text;
        while let Some((before, after_open)) = rest.split_once("{{") {
            if !before.is_empty() {
                parts.push(Part::Text(before.to_owned()));
            }
            let (inner, tail) = after_open.split_once("}}").ok_or(TemplateError::Unclosed)?;
            let name = inner
                .strip_prefix(SECRET_PREFIX)
                .ok_or(TemplateError::UnknownVariable)?;
            if !is_secret_name(name) {
                return Err(TemplateError::BadName);
            }
            parts.push(Part::Secret(name.to_owned()));
            rest = tail;
        }
        if !rest.is_empty() {
            parts.push(Part::Text(rest.to_owned()));
        }
        Ok(Template { parts })
    }

    pub fn secret_names(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().filter_map(|part| match part {
            Part::Secret(name) => Some(name.as_str()),
            Part::Text(_) => None,
        })
    }

    /// The text with every placeholder replaced by `lookup(name)`; the first name `lookup`
    /// does not know is returned as the error.
    pub fn render<'a>(&self, lookup: impl Fn(&str) -> Option<&'a str>) -> Result<String, String> {
        self.parts
            .iter()
            .map(|part| match part {
                Part::Text(text) => Ok(text.as_str()),
                Part::Secret(name) => lookup(name).ok_or_else(|| name.clone()),
            })
            .collect()
    }

    /// Holds at least one placeholder and, besides them, at most an authentication scheme word
    /// such as `Bearer`: nothing a reader could use without the secret behind it.
    pub fn is_secret_reference(&self) -> bool {
        self.secret_names().next().is_some()
            && self.parts.iter().all(|part| match part {
                Part::Secret(_) => true,
                Part::Text(text) => {
                    let word = text.trim().to_ascii_lowercase();
                    word.is_empty() || AUTH_SCHEMES.contains(&word.as_str())
                }
            })
    }
}
