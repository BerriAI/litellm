//! Python's `litellm_core_utils/url_utils.py`: `api_base` joining shared by every provider.

use litellm_python_compat::urllib::urlsplit;

/// Python's `_strip_trailing_slashes_keeping_the_scheme`.
fn strip_trailing_slashes_keeping_the_scheme(api_base: &str) -> String {
    let stripped = api_base.trim_end_matches('/');
    let parts = urlsplit(stripped);
    if !parts.scheme.is_empty()
        && parts.netloc.is_empty()
        && parts.path.is_empty()
        && parts.query.is_empty()
        && parts.fragment.is_empty()
    {
        return api_base.to_string();
    }
    if parts.query.is_empty() || !parts.path.ends_with('/') {
        return stripped.to_string();
    }
    let (before_query, query) = stripped.split_once('?').unwrap_or((stripped, ""));
    format!("{}?{query}", before_query.trim_end_matches('/'))
}

/// Python's `join_api_base`.
pub(crate) fn join_api_base(api_base: &str, route: &str) -> String {
    format!(
        "{}/{}",
        strip_trailing_slashes_keeping_the_scheme(api_base),
        route.trim_start_matches('/')
    )
}
