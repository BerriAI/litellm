//! xAI (https://docs.x.ai/docs/api-reference): chat tools are sent without `strict`, and message
//! `name` fields are not sent. The Responses endpoint takes the request as it is.

use litellm_ports::provider::{Protocol, ProtocolSet};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut, without_strict,
};

const ID: &str = "xai";

pub struct Xai;

pub static XAI: Xai = Xai;

impl CompatQuirks for Xai {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Responses)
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
        if without_strict(body.tools.as_deref_mut()) {
            report.rewritten.push("tools");
        }
        let named = body
            .messages
            .iter_mut()
            .map(|m| m.name.take().is_some())
            .filter(|named| *named)
            .count()
            > 0;
        if named {
            report.rewritten.push("messages.name");
            report.lossy.push("messages.name");
        }
        Ok(report)
    }
}
