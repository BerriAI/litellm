use litellm_util::secret::SecretValue;
use reqwest::header::HeaderValue;

use crate::error::ClientError;

/// How a client proves who it is. The credential is a bearer token or API key; its `Debug`
/// output is redacted by `SecretValue`.
#[derive(Debug, Clone, Default)]
pub enum Auth {
    #[default]
    None,
    Bearer(SecretValue),
}

impl Auth {
    /// The `Authorization` header value, marked sensitive so it never shows in header dumps.
    pub(crate) fn header_value(&self) -> Result<Option<HeaderValue>, ClientError> {
        match self {
            Auth::None => Ok(None),
            Auth::Bearer(secret) => {
                let mut value = HeaderValue::from_str(&format!("Bearer {}", secret.expose()))
                    .map_err(|_| {
                        ClientError::Transport("the credential is not a valid header value".into())
                    })?;
                value.set_sensitive(true);
                Ok(Some(value))
            }
        }
    }
}
