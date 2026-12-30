use serde::Serialize;

use crate::python_json;
use crate::tools::format_function_definitions;
use crate::types::{
    ContentItem, CountableContentBlock, CountableRequest, Message, MessageContent, TextValue,
    ToolChoice, ToolDefinition,
};
use crate::{Error, Unsupported};

const TOKENS_PER_MESSAGE: usize = 3;
const TOKENS_PER_NAME: usize = 1;
const REPLY_PRIMING_TOKENS: usize = 3;
const TOOL_DEFINITIONS_TOKENS: usize = 9;
const TOOLS_WITH_SYSTEM_MESSAGE_DISCOUNT: usize = 4;
const TOOL_CHOICE_NONE_TOKENS: usize = 1;
const NAMED_TOOL_CHOICE_TOKENS: usize = 7;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct InputTokenCount {
    pub model: Option<String>,
    pub input_tokens: usize,
}

/// A loaded tokenizer plus the message accounting Python applies on top of
/// it. Encoding is CPU-bound and synchronous; hosts run it off their event
/// loop.
pub struct TokenCounter {
    encoder: Box<dyn crate::Tokenizer>,
}

impl TokenCounter {
    pub fn new(tokenizer: impl crate::Tokenizer + 'static) -> Self {
        Self {
            encoder: Box::new(tokenizer),
        }
    }

    pub fn count_text(&self, text: &str) -> Result<usize, Error> {
        self.encoder.count_tokens(text)
    }

    /// Mirrors the host's key precedence: `messages`, then `prompt`, then
    /// `input`, then `query` plus `documents`.
    pub fn count_request(&self, request: &CountableRequest) -> Result<InputTokenCount, Error> {
        let input_tokens = if let Some(messages) = &request.messages {
            self.count_messages(request, messages)?
        } else if let Some(prompt) = &request.prompt {
            self.count_text_value(prompt)?
        } else if let Some(input) = &request.input {
            self.count_input_value(input)?
        } else if request.query.is_some() || request.documents.is_some() {
            self.count_optional_text_value(request.query.as_ref())?
                + self.count_optional_text_value(request.documents.as_ref())?
        } else {
            return Err(Unsupported::MissingInput.into());
        };
        Ok(InputTokenCount {
            model: request.model.clone(),
            input_tokens,
        })
    }

    fn count_messages(
        &self,
        request: &CountableRequest,
        messages: &[Message],
    ) -> Result<usize, Error> {
        let message_tokens = messages
            .iter()
            .map(|message| self.count_message(message))
            .sum::<Result<usize, _>>()?;
        let includes_system_message = messages
            .iter()
            .any(|message| message.role.as_deref() == Some("system"));
        let extra_tokens = self.count_extra(
            request.tools.as_deref().unwrap_or_default(),
            request.tool_choice.as_ref(),
            includes_system_message,
        )?;
        Ok(message_tokens + extra_tokens)
    }

    fn count_input_value(&self, value: &TextValue) -> Result<usize, Error> {
        match value {
            TextValue::List(items) => items
                .iter()
                .map(|item| self.count_input_item(item))
                .sum::<Result<usize, _>>(),
            _ => self.count_text_value(value),
        }
    }

    fn count_input_item(&self, item: &TextValue) -> Result<usize, Error> {
        let TextValue::Object(entries) = item else {
            return self.count_text_value(item);
        };
        if !matches!(entries.get("type"), Some(TextValue::Text(kind)) if kind == "reasoning") {
            return self.count_text_value(item);
        }
        let Some(TextValue::Text(encrypted_content)) = entries.get("encrypted_content") else {
            return self.count_text_value(item);
        };
        if encrypted_content.is_empty() {
            return self.count_text_value(item);
        }
        if may_be_minted_reasoning_json(encrypted_content) {
            return Err(Unsupported::ReasoningEncryptedContent.into());
        }
        self.count_text(&python_json::dumps_object_without_key(
            entries,
            "encrypted_content",
        )?)
    }

    fn count_optional_text_value(&self, value: Option<&TextValue>) -> Result<usize, Error> {
        value.map_or(Ok(0), |value| self.count_text_value(value))
    }

    /// `str()` for scalars, `json.dumps()` for objects, lists flattened, nulls
    /// skipped. Floats are declined because Python's `repr` and Rust's float
    /// formatting disagree on exponents.
    fn count_text_value(&self, value: &TextValue) -> Result<usize, Error> {
        match value {
            TextValue::Null => Ok(0),
            TextValue::Bool(true) => self.count_text("True"),
            TextValue::Bool(false) => self.count_text("False"),
            TextValue::Number(number) => match (number.as_i64(), number.as_u64()) {
                (Some(number), _) => self.count_text(itoa::Buffer::new().format(number)),
                (_, Some(number)) => self.count_text(itoa::Buffer::new().format(number)),
                _ => Err(Unsupported::FloatText.into()),
            },
            TextValue::Text(text) => self.count_text(text),
            TextValue::List(items) => items
                .iter()
                .map(|item| self.count_text_value(item))
                .sum::<Result<usize, _>>(),
            TextValue::Object(_) => self.count_text(&python_json::dumps(value)?),
        }
    }

    fn count_message(&self, message: &Message) -> Result<usize, Error> {
        let role_tokens = match &message.role {
            Some(role) => self.count_text(role)?,
            None => 0,
        };
        let name_tokens = match &message.name {
            Some(name) => self.count_text(name)? + TOKENS_PER_NAME,
            None => 0,
        };
        let content_tokens = match &message.content {
            Some(MessageContent::Text(text)) => self.count_text(text)?,
            Some(MessageContent::Blocks(items)) => items
                .iter()
                .map(|item| self.count_content_item(item))
                .sum::<Result<usize, _>>()?,
            None => 0,
        };
        Ok(TOKENS_PER_MESSAGE + role_tokens + name_tokens + content_tokens)
    }

    fn count_content_item(&self, item: &ContentItem) -> Result<usize, Error> {
        match item {
            ContentItem::Text(text) => self.count_text(text),
            ContentItem::Block(CountableContentBlock::Text { text }) => self.count_text(text),
            ContentItem::Block(CountableContentBlock::Thinking { thinking }) => {
                if thinking.is_empty() {
                    return Ok(0);
                }
                self.count_text(thinking)
            }
            ContentItem::Block(CountableContentBlock::ToolReference { tool_name }) => {
                match tool_name.as_deref().filter(|name| !name.is_empty()) {
                    Some(name) => self.count_text(name),
                    None => Ok(0),
                }
            }
            ContentItem::Block(CountableContentBlock::Unsupported) => {
                Err(Unsupported::ContentBlock.into())
            }
        }
    }

    fn count_extra(
        &self,
        tools: &[ToolDefinition],
        tool_choice: Option<&ToolChoice>,
        includes_system_message: bool,
    ) -> Result<usize, Error> {
        let tool_tokens = if tools.is_empty() {
            0
        } else {
            let definitions = self.count_text(&format_function_definitions(tools)?)?;
            let discount = if includes_system_message {
                TOOLS_WITH_SYSTEM_MESSAGE_DISCOUNT
            } else {
                0
            };
            definitions + TOOL_DEFINITIONS_TOKENS - discount
        };
        let choice_tokens = match tool_choice {
            _ if tools.is_empty() => 0,
            Some(ToolChoice::Mode(mode)) if mode == "none" => TOOL_CHOICE_NONE_TOKENS,
            Some(ToolChoice::Mode(_)) | None => 0,
            Some(ToolChoice::Named(named)) => {
                NAMED_TOOL_CHOICE_TOKENS + self.count_text(&named.function.name)?
            }
        };
        Ok(REPLY_PRIMING_TOKENS + tool_tokens + choice_tokens)
    }
}

fn may_be_minted_reasoning_json(encrypted_content: &str) -> bool {
    let unwrapped = encrypted_content
        .strip_prefix("litellm_enc:")
        .and_then(|rest| rest.split_once(';'))
        .map_or(encrypted_content, |(_, original)| original);
    encrypted_content.trim_start().starts_with('[') || unwrapped.trim_start().starts_with('[')
}
