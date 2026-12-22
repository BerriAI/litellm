//! Gemini Decisions on Vertex AI: the Gemini wire under a project and location, sent with a Google
//! access token

use litellm_auth::VertexParams;
use litellm_auth_gcp::{
    VertexConfig, get_vertex_ai_project,
    vertex::{vertex_credentials, vertex_location},
    vertex_credentials_json,
};
use litellm_llms_types::{
    formats::decisions::{DecisionsIRRequest, DecisionsIRResponse},
    providers::vertex_ai::GLOBAL_LOCATION,
};
use litellm_python_compat::urllib::quote;
use reqwest::header::HeaderMap;
use serde_json::Value;

use crate::{
    Error,
    base_llm::decisions::transformation::{
        BaseDecisionsConfig, DecisionsResponseError, SentRequest, UnsupportedDecisionsRequest,
    },
    gemini::decisions::transformation::{GEMINI_DECISIONS_CONFIG, GeminiDecisionsConfig},
    url_utils::join_api_base,
    vertex_ai::common_utils::{validate_vertex_location, vertex_region},
};

const GOOGLE_CLOUD_PROJECT_ENV: &str = "GOOGLE_CLOUD_PROJECT";
const USER_PROJECT_HEADER: &str = "x-goog-user-project";
const GOOGLE_AUTH_HEADERS: [&str; 2] = ["x-goog-api-key", USER_PROJECT_HEADER];
const API_VERSIONS: [&str; 2] = ["v1", "v1beta1"];

pub struct VertexAiDecisionsConfig {
    wire: GeminiDecisionsConfig,
}

pub const VERTEX_AI_DECISIONS_CONFIG: VertexAiDecisionsConfig = VertexAiDecisionsConfig {
    wire: GEMINI_DECISIONS_CONFIG,
};

pub const VERTEX_AI_SYSTEMONE_CONFIG: VertexAiDecisionsConfig = VertexAiDecisionsConfig {
    wire: GeminiDecisionsConfig {
        names_unnamed_model_under: Some("vertex_ai"),
    },
};

impl BaseDecisionsConfig for VertexAiDecisionsConfig {
    fn path(&self) -> &'static str {
        "/decisions"
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn secret_names(&self) -> Vec<&'static str> {
        [
            &[GOOGLE_CLOUD_PROJECT_ENV],
            litellm_auth_gcp::secret_names(),
        ]
        .concat()
    }

    fn supports_images(&self) -> bool {
        self.wire.supports_images()
    }

    fn inlines_remote_images(&self) -> bool {
        self.wire.inlines_remote_images()
    }

    fn max_total_image_bytes(&self) -> Option<usize> {
        self.wire.max_total_image_bytes()
    }

    fn fetches_within_total_image_bytes(&self) -> bool {
        self.wire.fetches_within_total_image_bytes()
    }

    fn systemone_config(&self) -> Option<&'static dyn BaseDecisionsConfig> {
        Some(&VERTEX_AI_SYSTEMONE_CONFIG)
    }

    fn get_complete_url(&self, api_base: &str, _model: &str) -> String {
        join_api_base(api_base, self.path())
    }

    fn transform_decisions_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        self.wire.transform_decisions_request(model, request)
    }

    fn logged_request(
        &self,
        model: &str,
        request: &DecisionsIRRequest,
    ) -> Result<Value, UnsupportedDecisionsRequest> {
        self.wire.logged_request(model, request)
    }

    fn transform_decisions_response(
        &self,
        sent: &SentRequest<'_>,
        headers: &HeaderMap,
        body: &[u8],
        request: &DecisionsIRRequest,
    ) -> Result<DecisionsIRResponse, DecisionsResponseError> {
        self.wire
            .transform_decisions_response(sent, headers, body, request)
    }
}

/// Python's `served_location`: where the call is sent, and what its price is read for
pub fn served_location(
    params: &VertexParams,
    supported_regions: &[String],
    secrets: &dyn Fn(&str) -> Option<String>,
) -> Result<String, Error> {
    let requested = vertex_location(params, secrets).unwrap_or_else(|| GLOBAL_LOCATION.to_owned());
    let location = vertex_region(Some(containing_multi_region(requested)), supported_regions);
    validate_vertex_location(&location)?;
    Ok(location)
}

fn containing_multi_region(location: String) -> String {
    match location.split_once('-') {
        Some(("us", _)) => "us".to_owned(),
        Some(("europe", _)) => "eu".to_owned(),
        _ => location,
    }
}

/// Python's `_resolved_project` without the project only a login can find
pub fn configured_project(
    params: &VertexParams,
    secrets: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    let config = VertexConfig::from_params(params);
    let from_credentials = || {
        let credentials = vertex_credentials_json(&config, secrets)?;
        ["project_id", "quota_project_id"]
            .into_iter()
            .filter_map(|field| credentials.get(field)?.as_str())
            .find(|project| !project.is_empty())
            .map(str::to_owned)
    };
    let from_environment =
        || secrets(GOOGLE_CLOUD_PROJECT_ENV).filter(|project| !project.is_empty());
    get_vertex_ai_project(&config, secrets).or_else(|| match vertex_credentials(params, secrets) {
        Some(_) => from_credentials().or_else(from_environment),
        None => from_environment().or_else(from_credentials),
    })
}

/// `api_base` with an API version, under the project and location the call is billed to
pub fn project_api_base(api_base: &str, project: &str, location: &str) -> String {
    let trimmed = api_base.trim_end_matches('/');
    let versioned = match trimmed.rsplit('/').next() {
        Some(last) if API_VERSIONS.contains(&last) => trimmed.to_owned(),
        _ => join_api_base(trimmed, "v1"),
    };
    let project = quote(project, "");
    join_api_base(
        &versioned,
        &format!("projects/{project}/locations/{location}"),
    )
}

/// The caller's headers without any Google key or project of theirs, billed to `project`
pub fn with_user_project(headers: Vec<(String, String)>, project: &str) -> Vec<(String, String)> {
    headers
        .into_iter()
        .filter(|(name, _)| {
            !GOOGLE_AUTH_HEADERS
                .iter()
                .any(|reserved| name.eq_ignore_ascii_case(reserved))
        })
        .chain([(USER_PROJECT_HEADER.to_owned(), project.to_owned())])
        .collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn lookup<'a>(values: &'a [(&str, &str)]) -> impl Fn(&str) -> Option<String> + 'a {
        |name| {
            values
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    const REGIONS: &[&str] = &["global", "us", "eu"];

    #[rstest]
    #[case::unset(json!({}), &[], REGIONS, Some("global"))]
    #[case::blank(json!({"vertex_location": ""}), &[], REGIONS, Some("global"))]
    #[case::single_us_region(json!({"vertex_location": "us-central1"}), &[], REGIONS, Some("us"))]
    #[case::single_eu_region(json!({"vertex_location": "europe-west4"}), &[], &[], Some("eu"))]
    #[case::not_served_there(json!({"vertex_location": "northamerica-northeast1"}), &[], REGIONS, Some("global"))]
    #[case::no_regions_listed(json!({"vertex_location": "asia-east1"}), &[], &[], Some("asia-east1"))]
    #[case::older_param_over_the_environment(json!({"vertex_ai_location": "eu"}), &[("VERTEXAI_LOCATION", "us")], REGIONS, Some("eu"))]
    #[case::first_environment_name(json!({}), &[("VERTEXAI_LOCATION", "us-east1"), ("VERTEX_LOCATION", "eu")], REGIONS, Some("us"))]
    #[case::second_environment_name(json!({}), &[("VERTEX_LOCATION", "europe-north1")], REGIONS, Some("eu"))]
    #[case::a_host(json!({"vertex_location": "evil.com/"}), &[], &[], None)]
    fn a_call_is_served_in_the_location_python_picks(
        #[case] params: Value,
        #[case] environment: &[(&str, &str)],
        #[case] regions: &[&str],
        #[case] expected: Option<&str>,
    ) {
        let regions: Vec<String> = regions.iter().map(|region| (*region).to_owned()).collect();

        let served = served_location(
            &serde_json::from_value(params).unwrap(),
            &regions,
            &lookup(environment),
        );

        assert_eq!(served.ok().as_deref(), expected);
    }

    const KEY: &str = r#"{"type": "service_account", "project_id": "key-project"}"#;
    const KEY_WITHOUT_PROJECT: &str = r#"{"type": "service_account"}"#;
    const USER: &str = r#"{"type": "authorized_user", "quota_project_id": "quota"}"#;
    const KEY_WITH_QUOTA: &str =
        r#"{"type": "service_account", "project_id": "key-project", "quota_project_id": "quota"}"#;
    const BLANK_PROJECT: &str =
        r#"{"type": "service_account", "project_id": "", "quota_project_id": "quota"}"#;

    #[rstest]
    #[case::param(json!({"vertex_project": "a", "vertex_ai_project": "b"}), &[("VERTEXAI_PROJECT", "e")], Some("a"))]
    #[case::older_param(json!({"vertex_ai_project": "b"}), &[("VERTEXAI_PROJECT", "e")], Some("b"))]
    #[case::vertex_environment(json!({}), &[("VERTEXAI_PROJECT", "e"), ("GOOGLE_CLOUD_PROJECT", "g")], Some("e"))]
    #[case::credentials(json!({"vertex_credentials": KEY}), &[("GOOGLE_CLOUD_PROJECT", "g")], Some("key-project"))]
    #[case::credentials_in_the_environment(json!({}), &[("VERTEXAI_CREDENTIALS", KEY), ("GOOGLE_CLOUD_PROJECT", "g")], Some("key-project"))]
    #[case::credentials_that_name_none(json!({"vertex_credentials": KEY_WITHOUT_PROJECT}), &[("GOOGLE_CLOUD_PROJECT", "g")], Some("g"))]
    #[case::quota_project(json!({"vertex_credentials": USER}), &[("GOOGLE_CLOUD_PROJECT", "g")], Some("quota"))]
    #[case::project_over_quota_project(json!({"vertex_credentials": KEY_WITH_QUOTA}), &[], Some("key-project"))]
    #[case::blank_project(json!({"vertex_credentials": BLANK_PROJECT}), &[], Some("quota"))]
    #[case::cloud_environment(json!({}), &[("GOOGLE_CLOUD_PROJECT", "g"), ("GOOGLE_APPLICATION_CREDENTIALS", "/nowhere.json")], Some("g"))]
    #[case::nothing(json!({}), &[], None)]
    fn the_project_is_read_in_pythons_order(
        #[case] params: Value,
        #[case] environment: &[(&str, &str)],
        #[case] expected: Option<&str>,
    ) {
        let project = configured_project(
            &serde_json::from_value(params).unwrap(),
            &lookup(environment),
        );

        assert_eq!(project.as_deref(), expected);
    }

    #[rstest]
    #[case::unversioned("https://h", "https://h/v1/projects/proj%20a/locations/us")]
    #[case::versioned("https://h/v1/", "https://h/v1/projects/proj%20a/locations/us")]
    #[case::beta(
        "https://h/v1beta1",
        "https://h/v1beta1/projects/proj%20a/locations/us"
    )]
    #[case::a_path(
        "https://h/gemini",
        "https://h/gemini/v1/projects/proj%20a/locations/us"
    )]
    fn the_project_path_follows_the_api_version(#[case] api_base: &str, #[case] expected: &str) {
        assert_eq!(project_api_base(api_base, "proj a", "us"), expected);
    }
}
