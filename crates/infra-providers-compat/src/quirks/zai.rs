//! Z.ai (https://docs.z.ai/api-reference/llm/chat-completion, checked 2026-11-16) and BigModel
//! (https://docs.bigmodel.cn, the same chat API): `response_format` takes `text` and
//! `json_object` only, so for Z.ai a `json_schema` becomes `json_object` plus a closing user
//! message that carries the schema. BigModel reports a context overflow as business code 1261 and
//! a content policy refusal as 1301 in `error.code`. The two specs share this hook.

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::Extra;
use litellm_protocol::chat::{Content, Message, ResponseFormat};
use serde_json::Value;

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut};

const CONTEXT_WINDOW_CODE: &str = "1261";
const CONTENT_POLICY_CODE: &str = "1301";

pub struct Zai {
    id: &'static str,
    schema_as_prompt: bool,
}

pub static ZAI: Zai = Zai {
    id: "zai",
    schema_as_prompt: true,
};
pub static BIGMODEL: Zai = Zai {
    id: "bigmodel",
    schema_as_prompt: false,
};

impl CompatQuirks for Zai {
    fn id(&self) -> &'static str {
        self.id
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn reads_flags(&self) -> bool {
        self.schema_as_prompt
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        if !self.schema_as_prompt {
            return Ok(QuirkReport::NONE);
        }
        if cx.flags.response_schema {
            return Ok(QuirkReport::NONE);
        }
        let schema = body
            .response_format
            .as_ref()
            .filter(|format| format.kind == "json_schema")
            .and_then(|format| format.json_schema.as_ref())
            .and_then(|json| json.schema.as_ref())
            .map(|schema| schema.get().to_owned());
        let Some(schema) = schema else {
            return Ok(QuirkReport::NONE);
        };
        body.response_format = Some(ResponseFormat {
            kind: "json_object".to_owned(),
            json_schema: None,
            extra: Extra::new(),
        });
        let prompt = Message::new(
            "user",
            &Content::Text(format!(
                "Use this JSON schema: \n    ```json\n    {schema}\n    ```"
            )),
        )
        .map_err(|e| QuirkError {
            quirk: self.id,
            reason: format!("cannot encode the schema prompt: {e}"),
        })?;
        body.messages.push(prompt);
        Ok(QuirkReport {
            rewritten: vec!["response_format", "messages"],
            lossy: vec!["response_format"],
        })
    }

    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        _status: u16,
        _headers: &HeaderMap,
        body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        if self.schema_as_prompt {
            return None;
        }
        let value: Value = serde_json::from_slice(body).ok()?;
        let code = match value.get("error")?.get("code")? {
            Value::String(code) => code.clone(),
            Value::Number(code) => code.to_string(),
            _ => return None,
        };
        match code.as_str() {
            CONTEXT_WINDOW_CODE => Some(UpstreamErrorClass::ContextWindow),
            CONTENT_POLICY_CODE => Some(UpstreamErrorClass::ContentPolicy),
            _ => None,
        }
    }
}
