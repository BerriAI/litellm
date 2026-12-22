//! Python's `litellm_core_utils/url_utils.py`: `api_base` joining shared by every provider.

use litellm_python_compat::urllib::urlsplit;
use url::Url;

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

/// Python's `add_path_to_api_base`: `ending_path` after the base's path, without repeating the
/// segments the base already ends with, and with the base's query kept
pub(crate) fn add_path_to_api_base(api_base: &str, ending_path: &str) -> String {
    let Ok(mut url) = Url::parse(api_base) else {
        return join_api_base(api_base, ending_path);
    };
    let base_path = url.path().to_owned();
    let base: Vec<&str> = base_path
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    let end: Vec<&str> = ending_path
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    let kept = (0..base.len())
        .find(|&start| end.get(..base.len() - start) == Some(&base[start..]))
        .unwrap_or(base.len());
    url.set_path(&format!(
        "/{}",
        [&base[..kept], &end[..]].concat().join("/")
    ));
    url.to_string()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::bare(
        "https://r.openai.azure.com",
        "https://r.openai.azure.com/openai/v1/decisions"
    )]
    #[case::trailing_slash(
        "https://r.openai.azure.com/",
        "https://r.openai.azure.com/openai/v1/decisions"
    )]
    #[case::shared_segments(
        "https://r.openai.azure.com/openai/v1",
        "https://r.openai.azure.com/openai/v1/decisions"
    )]
    #[case::other_path(
        "https://r.example.com/proxy",
        "https://r.example.com/proxy/openai/v1/decisions"
    )]
    #[case::query_kept(
        "https://r.openai.azure.com/openai?api-version=v1",
        "https://r.openai.azure.com/openai/v1/decisions?api-version=v1"
    )]
    fn the_route_is_added_once_after_the_base(#[case] api_base: &str, #[case] url: &str) {
        assert_eq!(add_path_to_api_base(api_base, "/openai/v1/decisions"), url);
    }
}
