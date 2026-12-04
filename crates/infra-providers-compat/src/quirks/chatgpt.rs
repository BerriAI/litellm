//! ChatGPT subscription models (reference `chatgpt/responses/transformation.py`; design §7.3.5,
//! user ruling 28 of 2026-12-04): the Codex backend serves the responses protocol with the calling
//! user's own ChatGPT token. It answers only as a stream and keeps nothing, so a request that does
//! not stream is refused, `store` is sent as `false`, encrypted reasoning is asked back in
//! `include` so a later turn can carry it, and system turns are sent as developer turns.

use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::responses;

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest};

const ID: &str = "chatgpt";
const ENCRYPTED_REASONING: &str = "reasoning.encrypted_content";

pub struct Chatgpt;

pub static CHATGPT: Chatgpt = Chatgpt;

impl CompatQuirks for Chatgpt {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Responses)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let FrozenBody::Responses(body) = &mut req.body else {
            return Ok(QuirkReport::NONE);
        };
        if body.stream != Some(true) {
            return Err(QuirkError {
                quirk: ID,
                reason: "the ChatGPT backend answers only as a stream".to_owned(),
            });
        }
        let mut report = QuirkReport::default();
        if body.store != Some(false) {
            body.store = Some(false);
            report.rewritten.push("store");
        }
        let include = body.include.get_or_insert_with(Vec::new);
        if !include.iter().any(|item| item == ENCRYPTED_REASONING) {
            include.push(ENCRYPTED_REASONING.to_owned());
            report.rewritten.push("include");
        }
        if developer_turns(body) {
            report.rewritten.push("input");
        }
        Ok(report)
    }
}

/// Sends every system message of the input as a developer message; whether any was.
fn developer_turns(body: &mut responses::Request) -> bool {
    let Some(responses::Input::Items(items)) = &mut body.input else {
        return false;
    };
    let mut moved = false;
    for item in items.iter_mut() {
        if let responses::Item::Message(message) = item
            && message.role == "system"
        {
            "developer".clone_into(&mut message.role);
            moved = true;
        }
    }
    moved
}
