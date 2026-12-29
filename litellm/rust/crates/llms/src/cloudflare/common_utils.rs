//! Workers AI: the account's run URL, model names and the `result` envelope

use serde_json::Value;

use litellm_env::Lookup;

use crate::url_utils::join_api_base;

pub const CLOUDFLARE_ACCOUNT_ID_ENV: &str = "CLOUDFLARE_ACCOUNT_ID";
pub const CLOUDFLARE_MISSING_API_BASE_MESSAGE: &str =
    "Missing CLOUDFLARE_ACCOUNT_ID - set CLOUDFLARE_ACCOUNT_ID or pass api_base explicitly";

pub fn workers_ai_default_api_base(secrets: &dyn Lookup) -> Option<String> {
    let account_id = secrets.get(CLOUDFLARE_ACCOUNT_ID_ENV)?;
    let account_id = account_id.trim();
    (!account_id.is_empty())
        .then(|| format!("https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run"))
}

pub fn workers_ai_canonical_model(model: &str) -> String {
    if model.starts_with("@cf/") {
        return model.to_owned();
    }
    format!("@cf/cloudflare/{model}")
}

pub fn workers_ai_request_model(model: &str) -> &str {
    model.rsplit('/').next().unwrap_or(model)
}

pub fn workers_ai_run_url(api_base: &str, model: &str) -> String {
    let api_base = api_base.trim_end_matches('/');
    if let Some(account) = api_base.strip_suffix("/ai/v1") {
        return join_api_base(account, &format!("ai/run/{model}"));
    }
    if api_base.ends_with("/ai/run") {
        return format!("{api_base}/{model}");
    }
    join_api_base(api_base, &format!("ai/run/{model}"))
}

/// The answer inside Workers AI's `{"result": ...}` envelope, or the payload when it has none
pub fn unwrap_workers_ai_result(payload: Value) -> Value {
    match payload {
        Value::Object(mut fields)
            if !fields.contains_key("answers")
                && matches!(fields.get("result"), Some(Value::Object(_))) =>
        {
            fields.remove("result").unwrap_or_default()
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    #[case::account(
        "https://api.cloudflare.com/client/v4/accounts/a/ai/run",
        "https://api.cloudflare.com/client/v4/accounts/a/ai/run/@cf/m"
    )]
    #[case::openai_compatible(
        "https://api.cloudflare.com/client/v4/accounts/a/ai/v1/",
        "https://api.cloudflare.com/client/v4/accounts/a/ai/run/@cf/m"
    )]
    #[case::bare("https://gateway.example", "https://gateway.example/ai/run/@cf/m")]
    fn the_run_url_ends_in_the_model(#[case] api_base: &str, #[case] url: &str) {
        assert_eq!(workers_ai_run_url(api_base, "@cf/m"), url);
    }

    #[rstest]
    #[case::short("clef", "@cf/cloudflare/clef")]
    #[case::full("@cf/acme/clef", "@cf/acme/clef")]
    fn a_short_model_name_is_cloudflares_own(#[case] model: &str, #[case] canonical: &str) {
        assert_eq!(workers_ai_canonical_model(model), canonical);
    }

    #[rstest]
    #[case::envelope(json!({"result": {"answers": {}}, "success": true}), json!({"answers": {}}))]
    #[case::bare(json!({"answers": {}, "result": 1}), json!({"answers": {}, "result": 1}))]
    #[case::scalar_result(json!({"result": 1}), json!({"result": 1}))]
    fn the_result_envelope_is_unwrapped(#[case] payload: Value, #[case] unwrapped: Value) {
        assert_eq!(unwrap_workers_ai_result(payload), unwrapped);
    }

    #[rstest]
    #[case::set(
        Some(" acct "),
        Some("https://api.cloudflare.com/client/v4/accounts/acct/ai/run")
    )]
    #[case::blank(Some("  "), None)]
    #[case::unset(None, None)]
    fn the_default_base_needs_an_account_id(
        #[case] account_id: Option<&'static str>,
        #[case] api_base: Option<&str>,
    ) {
        let secrets = |_: &str| account_id.map(str::to_owned);

        assert_eq!(workers_ai_default_api_base(&secrets).as_deref(), api_base);
    }
}
