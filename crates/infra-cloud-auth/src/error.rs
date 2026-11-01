//! Error type of the cloud credential chains.

use std::error::Error as StdError;

/// Failure of a credential chain, signer or token fetch. Messages never contain credentials
/// or URLs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CloudAuthError {
    /// Credentials could not be configured or acquired.
    #[error("credentials: {0}")]
    Credentials(String),
    /// Request signing failed.
    #[error("sign: {0}")]
    Sign(String),
    /// A token could not be fetched.
    #[error("token: {0}")]
    Token(String),
    /// The service account JSON is malformed or incomplete.
    #[error("invalid service account: {0}")]
    InvalidServiceAccount(String),
}

/// `err` and its source chain on one line, with every `http(s)://` URL replaced by `<url>`
/// (SDK errors may carry endpoint URLs).
pub(crate) fn chain_message(err: &(dyn StdError + 'static)) -> String {
    let mut parts = vec![err.to_string()];
    let mut source = err.source();
    while let Some(next) = source {
        let text = next.to_string();
        if parts.last() != Some(&text) {
            parts.push(text);
        }
        source = next.source();
    }
    redact_urls(&parts.join(": "))
}

fn redact_urls(text: &str) -> String {
    text.split(' ')
        .map(|word| {
            if word.contains("http://") || word.contains("https://") {
                "<url>"
            } else {
                word
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
