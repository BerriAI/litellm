//! OVHcloud AI Endpoints (reference litellm/llms/ovhcloud, checked 2026-11-16): the field that
//! carries a model's reasoning moved from `reasoning_content` to `reasoning`, so a string
//! `reasoning` of a message or a streamed delta is read as `reasoning_content`.

use litellm_ports::provider::{Protocol, ProtocolSet};

use super::{
    ChunkAction, CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamChunk, UpstreamResponse,
    chat_chunk, chat_response, reasoning_to_content,
};

pub struct Ovhcloud;

pub static OVHCLOUD: Ovhcloud = Ovhcloud;

impl CompatQuirks for Ovhcloud {
    fn id(&self) -> &'static str {
        "ovhcloud"
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(resp) = chat_response(resp) else {
            return Ok(QuirkReport::NONE);
        };
        let renamed = resp
            .choices
            .iter_mut()
            .map(|choice| {
                let message = &mut choice.message;
                reasoning_to_content(&mut message.extra, &mut message.reasoning_content)
            })
            .filter(|renamed| *renamed)
            .count()
            > 0;
        Ok(if renamed {
            QuirkReport {
                rewritten: vec!["reasoning_content"],
                lossy: Vec::new(),
            }
        } else {
            QuirkReport::NONE
        })
    }

    fn rewrite_chunk(
        &self,
        _cx: &QuirkCx<'_>,
        chunk: &mut UpstreamChunk,
    ) -> Result<ChunkAction, QuirkError> {
        if let Some(chunk) = chat_chunk(chunk) {
            for choice in &mut chunk.choices {
                let delta = &mut choice.delta;
                reasoning_to_content(&mut delta.extra, &mut delta.reasoning_content);
            }
        }
        Ok(ChunkAction::Keep)
    }
}
