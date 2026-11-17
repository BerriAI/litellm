//! Heroku (https://devcenter.heroku.com/articles/heroku-inference-api-v1-chat-completions),
//! ModelScope and SambaNova take a message's content as a string: a list of text parts becomes one string, a
//! list with any other part (an image) is sent as it is. The specs share this hook.

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::chat::{self, Content, ContentPart};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut, content_of,
    set_content,
};

pub struct FlatText {
    id: &'static str,
}

pub static HEROKU: FlatText = FlatText { id: "heroku" };
pub static MODELSCOPE: FlatText = FlatText { id: "modelscope" };
pub static SAMBANOVA: FlatText = FlatText { id: "sambanova" };
pub static DOCKER_MODEL_RUNNER: DockerModelRunner = DockerModelRunner;

impl CompatQuirks for FlatText {
    fn id(&self) -> &'static str {
        self.id
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        flatten_chat_request(self.id, req)
    }
}

/// Docker Model Runner serves chat, text completion and embeddings and flattens chat text lists
/// like the flat-text upstreams above.
pub struct DockerModelRunner;

impl CompatQuirks for DockerModelRunner {
    fn id(&self) -> &'static str {
        "docker_model_runner"
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::TextCompletion)
            .with(Protocol::Embeddings)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        flatten_chat_request(self.id(), req)
    }
}

fn flatten_chat_request(
    quirk: &'static str,
    req: &mut UpstreamRequest,
) -> Result<QuirkReport, QuirkError> {
    let Some(body) = chat_mut(req) else {
        return Ok(QuirkReport::NONE);
    };
    let mut report = QuirkReport::default();
    if flatten_text_lists(quirk, &mut body.messages)? {
        report.rewritten.push("messages.content");
    }
    Ok(report)
}

/// Turns every content list of text parts into one string; a list with any other part stays.
pub(super) fn flatten_text_lists(
    quirk: &'static str,
    messages: &mut [chat::Message],
) -> Result<bool, QuirkError> {
    let mut flattened = false;
    for message in messages {
        let Some(Content::Parts(parts)) = content_of(quirk, message)? else {
            continue;
        };
        let Some(text) = joined_text(&parts) else {
            continue;
        };
        set_content(quirk, message, &Content::Text(text))?;
        flattened = true;
    }
    Ok(flattened)
}

fn joined_text(parts: &[ContentPart]) -> Option<String> {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}
