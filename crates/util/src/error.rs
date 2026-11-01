use std::{error::Error, fmt, ops::Deref, sync::Arc};

pub struct Report<'a>(&'a (dyn Error + 'static));

impl<'a> Report<'a> {
    pub fn new(error: &'a (dyn Error + 'static)) -> Self {
        Self(error)
    }
}

impl fmt::Display for Report<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)?;
        std::iter::successors(self.0.source(), |&cause| cause.source())
            .try_for_each(|cause| write!(formatter, ": {cause}"))
    }
}

pub fn find<'a, T: Error + 'static>(error: &'a (dyn Error + 'static)) -> Option<&'a T> {
    std::iter::successors(Some(error), |&cause| cause.source()).find_map(|cause| {
        cause
            .downcast_ref::<T>()
            .or_else(|| cause.downcast_ref::<Source>()?.downcast_ref::<T>())
    })
}

#[derive(Clone, Debug, thiserror::Error)]
#[error(transparent)]
pub struct Source(Arc<dyn Error + Send + Sync>);

impl Source {
    pub fn new(error: impl Error + Send + Sync + 'static) -> Self {
        Self(Arc::new(error))
    }
}

impl From<Box<dyn Error + Send + Sync>> for Source {
    fn from(error: Box<dyn Error + Send + Sync>) -> Self {
        Self(Arc::from(error))
    }
}

impl Deref for Source {
    type Target = dyn Error + Send + Sync;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

impl PartialEq for Source {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Source {}

/// The text of a `serde` deserialization error without the input it quotes. serde's standard
/// messages name the offending value (`invalid type: string "…", expected …`,
/// `unknown variant `…``); in a configuration file that value may be a secret pasted into the
/// wrong key, so those messages are reduced to their category (and the kind of input found)
/// plus what was expected. Every other message is kept: missing and unknown keys, lengths, and
/// custom messages, which by convention never quote input.
pub fn value_free_de_message(message: &str) -> String {
    let expected = |rest: &str| {
        rest.rsplit_once(", expected ")
            .map(|(_, expected)| format!(", expected {expected}"))
            .unwrap_or_default()
    };
    if let Some(rest) = message.strip_prefix("invalid type: ") {
        // A found kind without a value is followed directly by the comma (`map, expected …`).
        let found = rest
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .trim_end_matches(',');
        format!("invalid type: found {found}{}", expected(rest))
    } else if let Some(rest) = message.strip_prefix("invalid value: ") {
        format!("invalid value{}", expected(rest))
    } else if let Some(rest) = message.strip_prefix("unknown variant ") {
        // serde ends the message with ", expected <variants>", or with this when there are none.
        if rest.ends_with(", there are no variants") {
            return "unknown variant".to_owned();
        }
        format!("unknown variant{}", expected(rest))
    } else {
        message.to_owned()
    }
}
