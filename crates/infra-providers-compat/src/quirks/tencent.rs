//! Tencent TokenHub (https://cloud.tencent.com/document/product/1823/130079, checked 2026-11-15):
//! thinking is switched with the `thinking` object. A client's `reasoning_effort` becomes that
//! object, `none` turning thinking off and any other level on. The level itself is not sent, the
//! values the models take differ per model. An explicit `thinking` object is sent as it is. A
//! model the catalog marks adaptive-only takes `adaptive` where the request says `enabled`; a
//! budget that is not an integer is dropped then, as the reference does.

use litellm_ports::provider::{Protocol, ProtocolSet};
use serde_json::{Value, json};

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

    fn reads_flags(&self) -> bool {
        true
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport::default();
        if let Some(effort) = body.reasoning_effort.take() {
            report.rewritten.push("reasoning_effort");
            if effort != OFF {
                report.lossy.push("reasoning_effort");
            }
            if !body.extra.contains_key("thinking") {
                let kind = if effort == OFF { "disabled" } else { "enabled" };
                body.extra
                    .insert("thinking".to_owned(), json!({ "type": kind }));
                report.rewritten.push("thinking");
            }
        }
        if cx.flags.adaptive_thinking
            && let Some(Value::Object(thinking)) = body.extra.get_mut("thinking")
            && thinking.get("type").and_then(Value::as_str) == Some("enabled")
        {
            thinking.insert("type".to_owned(), Value::String("adaptive".to_owned()));
            if thinking
                .get("budget_tokens")
                .is_some_and(|budget| !budget.is_i64() && !budget.is_u64())
            {
                thinking.remove("budget_tokens");
                report.lossy.push("thinking.budget_tokens");
            }
            report.rewritten.push("thinking");
        }
        Ok(report)
    }
}
