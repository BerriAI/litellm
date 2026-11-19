//! Tencent TokenHub (https://cloud.tencent.com/document/product/1823/130079, checked 2026-11-15):
//! thinking is switched with the `thinking` object. A client's `reasoning_effort` becomes that
//! object, `none` turning thinking off and any other level on. The level itself is not sent, the
//! values the models take differ per model. An explicit `thinking` object is sent as it is.

use litellm_ports::provider::{Protocol, ProtocolSet};
use serde_json::json;

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut};

const ID: &str = "tencent";
const OFF: &str = "none";

pub struct Tencent;

pub static TENCENT: Tencent = Tencent;

impl CompatQuirks for Tencent {
    fn id(&self) -> &'static str {
        ID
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
        let Some(effort) = body.reasoning_effort.take() else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport {
            rewritten: vec!["reasoning_effort"],
            lossy: Vec::new(),
        };
        if effort != OFF {
            report.lossy.push("reasoning_effort");
        }
        if !body.extra.contains_key("thinking") {
            let kind = if effort == OFF { "disabled" } else { "enabled" };
            body.extra
                .insert("thinking".to_owned(), json!({ "type": kind }));
            report.rewritten.push("thinking");
        }
        Ok(report)
    }
}
