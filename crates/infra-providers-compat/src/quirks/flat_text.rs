//! Heroku (https://devcenter.heroku.com/articles/heroku-inference-api-v1-chat-completions),
//! ModelScope and SambaNova take a message's content as a string: a list of text parts becomes one string, a
//! list with any other part (an image) is sent as it is. The specs share this hook.

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::chat::{Content, ContentPart};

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
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport::default();
        for message in &mut body.messages {
            let Some(Content::Parts(parts)) = content_of(self.id, message)? else {
                continue;
            };
            let Some(text) = joined_text(&parts) else {
                continue;
            };
            set_content(self.id, message, &Content::Text(text))?;
            if report.rewritten.is_empty() {
                report.rewritten.push("messages.content");
            }
        }
        Ok(report)
    }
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
