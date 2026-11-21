#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptRef {
    pub name: String,
    pub version: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RefError {
    #[error("the prompt id is empty")]
    Empty,
    #[error("the prompt version is not a positive number")]
    InvalidVersion,
}

const VERSION_MARKER: &str = ".v";

/// Splits `{name}.v{n}` strictly (`^(.+)\.v(\d+)$`, the last `.v` followed by ASCII digits only).
/// `prompt_version`, when given, wins over the suffix; the suffix is cut from the name either
/// way. Nothing else is cut, so `my_values` and `a_v2` keep their names.
pub fn parse(prompt_id: &str, prompt_version: Option<u32>) -> Result<PromptRef, RefError> {
    if prompt_id.is_empty() {
        return Err(RefError::Empty);
    }
    if prompt_version == Some(0) {
        return Err(RefError::InvalidVersion);
    }
    let (name, suffix) = split_suffix(prompt_id)?;
    Ok(PromptRef {
        name: name.to_owned(),
        version: prompt_version.or(suffix),
    })
}

fn split_suffix(prompt_id: &str) -> Result<(&str, Option<u32>), RefError> {
    let Some((at, _)) = prompt_id.rmatch_indices(VERSION_MARKER).next() else {
        return Ok((prompt_id, None));
    };
    let digits = prompt_id
        .get(at + VERSION_MARKER.len()..)
        .unwrap_or_default();
    let name = prompt_id.get(..at).unwrap_or_default();
    if name.is_empty() || digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Ok((prompt_id, None));
    }
    match digits.parse::<u32>() {
        Ok(version) if version > 0 => Ok((name, Some(version))),
        _ => Err(RefError::InvalidVersion),
    }
}
