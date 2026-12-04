//! Verdicts and the edits a guardrail may make (§8.20.1). A guardrail cannot widen what it
//! may touch: edits only address positions present in the input.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use super::input::{GuardrailInput, TextPath, TextRef};
use super::retrieve::RetrieveTool;
use crate::ids::ModelGroupId;

pub const MAX_EDITED_TEXT_BYTES: usize = 1024 * 1024;
const MAX_LABEL_BYTES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LabelError {
    #[error("label must be 1 to 64 characters")]
    Length,
    #[error("label may only contain ASCII letters, digits and `_-./ `")]
    Charset,
}

/// A short category or entity name. The charset is closed so a driver cannot smuggle
/// matched text into a detection.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DetectionLabel(String);

impl DetectionLabel {
    pub fn new(label: &str) -> Result<DetectionLabel, LabelError> {
        if label.is_empty() || label.len() > MAX_LABEL_BYTES {
            return Err(LabelError::Length);
        }
        let allowed =
            |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ' ');
        if !label.chars().all(allowed) {
            return Err(LabelError::Charset);
        }
        Ok(DetectionLabel(label.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score(f32);

impl Score {
    pub fn new(value: f32) -> Option<Score> {
        (0.0..=1.0).contains(&value).then_some(Score(value))
    }

    pub fn get(&self) -> f32 {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityCount {
    pub entity_type: DetectionLabel,
    pub count: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub categories: Vec<DetectionLabel>,
    pub score: Option<Score>,
    pub entities: Vec<EntityCount>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockStatus {
    BadRequest,
    Forbidden,
    Unprocessable,
}

impl BlockStatus {
    /// A driver may ask for any status; only 403 and 422 are honoured, everything else is 400.
    pub fn from_driver(status: u16) -> BlockStatus {
        match status {
            403 => BlockStatus::Forbidden,
            422 => BlockStatus::Unprocessable,
            _ => BlockStatus::BadRequest,
        }
    }

    pub fn code(self) -> u16 {
        match self {
            BlockStatus::BadRequest => 400,
            BlockStatus::Forbidden => 403,
            BlockStatus::Unprocessable => 422,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockPresentation {
    Error { status: BlockStatus },
    ContentFilter,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Blocked {
    pub guardrail: String,
    pub reason: String,
    pub categories: Vec<DetectionLabel>,
    pub detection: Option<Detection>,
    pub presentation: BlockPresentation,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Allow,
    Modify(GuardrailEdits),
    Flag(Detection),
    Block(Blocked),
    Route(ModelGroupId),
}

/// Replaces the whole text at `path`, or only the bytes in `span`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextEdit {
    pub path: TextPath,
    pub span: Option<Range<usize>>,
    pub replacement: String,
}

/// `model` and `metadata` exist so that a driver response asking for them is representable
/// and refused, instead of being silently dropped.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GuardrailEdits {
    pub texts: Vec<TextEdit>,
    /// Tool definitions or calls to remove from the body, each by the path the input gave it.
    pub drop_tool_calls: Vec<TextPath>,
    /// Asks the gateway to keep the original of every edited text and to offer the model the
    /// retrieve tool for it. Only a driver whose manifest declares `adds_tools` is heard, and the
    /// request is never given a tool the driver defines.
    pub retrieval: Option<RetrieveTool>,
    pub model: Option<ModelGroupId>,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedEdits {
    pub texts: Vec<TextRef>,
    pub dropped: Vec<TextPath>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EditError {
    #[error("edit addresses a position absent from the input: {0:?}")]
    UnknownPosition(TextPath),
    #[error("edit span is outside the text at {0:?}")]
    SpanOutOfBounds(TextPath),
    #[error("edited text at {path:?} would be {bytes} bytes, above the 1 MiB limit")]
    TooLong { path: TextPath, bytes: usize },
    #[error("more than one edit addresses {0:?}")]
    DuplicatePosition(TextPath),
    #[error("a guardrail cannot change the model")]
    ModelChange,
    #[error("a guardrail cannot change request metadata")]
    MetadataChange,
    #[error("a guardrail cannot add a tool unless its driver declares `adds_tools`")]
    ToolNotDeclared,
}

impl GuardrailEdits {
    /// [`GuardrailEdits::apply_for`] for a driver that may not add a tool.
    pub fn apply(self, input: &GuardrailInput) -> Result<AppliedEdits, EditError> {
        self.apply_for(input, false).map(|(applied, _)| applied)
    }

    /// Checks the edits against `input` and returns them with the retrieve tool they ask for.
    /// `may_add_tools` is whether the driver declares `adds_tools`; a request for a tool from one
    /// that does not is refused.
    pub fn apply_for(
        self,
        input: &GuardrailInput,
        may_add_tools: bool,
    ) -> Result<(AppliedEdits, Option<RetrieveTool>), EditError> {
        if self.retrieval.is_some() && !may_add_tools {
            return Err(EditError::ToolNotDeclared);
        }
        let retrieval = self.retrieval;
        if self.model.is_some() {
            return Err(EditError::ModelChange);
        }
        if !self.metadata.is_empty() {
            return Err(EditError::MetadataChange);
        }
        let mut originals: HashMap<&TextPath, &str> = HashMap::with_capacity(input.texts.len());
        for t in &input.texts {
            originals.entry(&t.path).or_insert(t.text.as_str());
        }
        let mut seen: HashSet<&TextPath> = HashSet::with_capacity(self.texts.len());
        let mut applied = Vec::with_capacity(self.texts.len());
        for edit in &self.texts {
            let original = originals
                .get(&edit.path)
                .ok_or_else(|| EditError::UnknownPosition(edit.path.clone()))?;
            if !seen.insert(&edit.path) {
                return Err(EditError::DuplicatePosition(edit.path.clone()));
            }
            let text = edited_text(&edit.path, original, edit)?;
            if text.len() > MAX_EDITED_TEXT_BYTES {
                return Err(EditError::TooLong {
                    path: edit.path.clone(),
                    bytes: text.len(),
                });
            }
            applied.push(TextRef {
                path: edit.path.clone(),
                text,
            });
        }
        let known: HashSet<&TextPath> = input
            .tools
            .iter()
            .map(|tool| &tool.path)
            .chain(input.tool_calls.iter().map(|call| &call.path))
            .collect();
        let mut dropped: Vec<TextPath> = Vec::with_capacity(self.drop_tool_calls.len());
        for path in self.drop_tool_calls {
            if !known.contains(&path) {
                return Err(EditError::UnknownPosition(path));
            }
            if dropped.contains(&path) {
                return Err(EditError::DuplicatePosition(path));
            }
            dropped.push(path);
        }
        Ok((
            AppliedEdits {
                texts: applied,
                dropped,
            },
            retrieval,
        ))
    }
}

fn edited_text(path: &TextPath, original: &str, edit: &TextEdit) -> Result<String, EditError> {
    let Some(span) = &edit.span else {
        return Ok(edit.replacement.clone());
    };
    let out_of_bounds = || EditError::SpanOutOfBounds(path.clone());
    let head = original.get(..span.start).ok_or_else(out_of_bounds)?;
    original.get(span.clone()).ok_or_else(out_of_bounds)?;
    let tail = original.get(span.end..).ok_or_else(out_of_bounds)?;
    Ok([head, edit.replacement.as_str(), tail].concat())
}
