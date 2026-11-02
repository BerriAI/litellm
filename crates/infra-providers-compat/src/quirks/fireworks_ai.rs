//! Fireworks AI (https://docs.fireworks.ai/api-reference/post-chatcompletions): chat and
//! completion models are addressed by resource name (`accounts/<account>/models/<id>`, or
//! `…/routers/<id>`; an id with `#` names a deployment and is sent as it is), tools are sent
//! without `strict`, and `tool_choice = "required"` is spelled `any`.

use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::chat::ToolChoice;

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, without_strict};

const ID: &str = "fireworks_ai";
const AZURE_FOUNDRY_PREFIX: &str = "FW-";
const FIREROUTER: &str = "firerouter";
const ROUTER_SHORT_NAMES: [&str; 3] = [FIREROUTER, "auto", "auto-instant"];

pub struct FireworksAi;

pub static FIREWORKS_AI: FireworksAi = FireworksAi;

impl CompatQuirks for FireworksAi {
    fn id(&self) -> &'static str {
        ID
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
        let mut report = QuirkReport::default();
        let model = match &mut req.body {
            FrozenBody::Chat(body) => {
                if without_strict(body.tools.as_deref_mut()) {
                    report.rewritten.push("tools");
                }
                if matches!(&body.tool_choice, Some(ToolChoice::Mode(mode)) if mode == "required") {
                    body.tool_choice = Some(ToolChoice::Mode("any".to_owned()));
                    report.rewritten.push("tool_choice");
                }
                &mut body.model
            }
            FrozenBody::Completions(body) => &mut body.model,
            FrozenBody::Embeddings(_) | FrozenBody::Messages(_) | FrozenBody::Responses(_) => {
                return Ok(report);
            }
        };
        let resource = resource_name(model);
        if resource != *model {
            *model = resource;
            report.rewritten.push("model");
        }
        Ok(report)
    }
}

fn resource_name(model: &str) -> String {
    if model.starts_with("accounts/")
        || model.starts_with(AZURE_FOUNDRY_PREFIX)
        || model.contains('#')
    {
        return model.to_owned();
    }
    if model.starts_with("routers/") || model.starts_with("models/") {
        return format!("accounts/fireworks/{model}");
    }
    let router = model.ends_with("-fast")
        || ROUTER_SHORT_NAMES.contains(&model)
        || model.starts_with(&format!("{FIREROUTER}/"));
    if router {
        format!("accounts/fireworks/routers/{model}")
    } else {
        format!("accounts/fireworks/models/{model}")
    }
}
