//! Snowflake Cortex embeddings [实现期回写 2026-12-04，按 Python 参考]. Evidence is the reference
//! gateway (`litellm/llms/snowflake/embedding/transformation.py` and
//! `tests/unit/llms/snowflake/embedding/test_snowflake_embedding.py` at a713ed6bab, read
//! 2026-12-04, not recorded); the vendor page was not read. The call is `POST
//! {account}/api/v2/cortex/inference:embed`, outside the `cortex/v1` base the chat and Messages
//! routes share, so the URL is the deployment's base with its trailing `/v1` replaced by
//! `/inference:embed`. The body names the input `text` (`{text, model}`), and each vector of the
//! answer arrives wrapped in a one-element list, which is unwrapped; a wrapper that does not hold
//! exactly one vector fails the call. Token arrays are refused (the service embeds text). Chat and
//! Messages pass unchanged.

use litellm_domain::router::policy::Endpoint;
use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::embeddings::Input;
use serde_json::Value;
use url::Url;

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest};

const ID: &str = "snowflake";
const EMBED_PATH: &str = "/inference:embed";
const INPUT_RENAME: [(&str, &str); 1] = [("input", "text")];

pub struct Snowflake;

pub static SNOWFLAKE: Snowflake = Snowflake;

fn refused(reason: &str) -> QuirkError {
    QuirkError {
        quirk: ID,
        reason: reason.to_owned(),
    }
}

impl CompatQuirks for Snowflake {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Messages)
            .with(Protocol::Embeddings)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        if let FrozenBody::Embeddings(body) = &req.body
            && matches!(body.input, Input::Tokens(_) | Input::TokenArrays(_))
        {
            return Err(refused("the embed service takes text, not token arrays"));
        }
        Ok(QuirkReport::NONE)
    }

    fn resolve_url(&self, cx: &QuirkCx<'_>, endpoint: &Endpoint) -> Option<Url> {
        let Endpoint::Url { base_url } = endpoint else {
            return None;
        };
        if cx.protocol != Protocol::Embeddings {
            return None;
        }
        let path = base_url.path().trim_end_matches('/');
        let root = path.strip_suffix("/v1").unwrap_or(path);
        let mut url = base_url.clone();
        url.set_path(&format!("{root}{EMBED_PATH}"));
        Some(url)
    }

    fn wire_renames(&self, cx: &QuirkCx<'_>) -> &'static [(&'static str, &'static str)] {
        if cx.protocol == Protocol::Embeddings {
            &INPUT_RENAME
        } else {
            &[]
        }
    }

    fn rewrites_raw(&self, cx: &QuirkCx<'_>) -> bool {
        cx.protocol == Protocol::Embeddings
    }

    fn rewrite_raw(&self, _cx: &QuirkCx<'_>, body: &mut Value) -> Result<(), QuirkError> {
        let data = body
            .get_mut("data")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| refused("the embed answer has no data list"))?;
        for item in data {
            let embedding = item
                .get_mut("embedding")
                .ok_or_else(|| refused("an embed item has no embedding"))?;
            let vector = match embedding.take() {
                Value::Array(mut wrapped)
                    if wrapped.len() == 1 && wrapped.first().is_some_and(Value::is_array) =>
                {
                    wrapped.pop().unwrap_or_default()
                }
                _ => return Err(refused("an embedding is not one wrapped vector")),
            };
            *embedding = vector;
        }
        Ok(())
    }
}
