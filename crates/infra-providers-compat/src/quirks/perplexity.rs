//! Perplexity Agent API (https://docs.perplexity.ai/api-reference/responses-post, read through the
//! reference gateway): a failed run is answered with HTTP 200 and `status: failed`, which is no
//! response and fails closed.

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::responses::Status;

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamResponse};

pub struct Perplexity;

pub static PERPLEXITY: Perplexity = Perplexity;

impl CompatQuirks for Perplexity {
    fn id(&self) -> &'static str {
        "perplexity"
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Responses)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        match resp {
            UpstreamResponse::Responses(response) if response.status == Some(Status::Failed) => {
                Err(QuirkError {
                    quirk: "perplexity",
                    reason: "the answer reports status failed".to_owned(),
                })
            }
            _ => Ok(QuirkReport::NONE),
        }
    }
}
