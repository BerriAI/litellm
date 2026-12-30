//! Starlette's `redirect_slashes` for a route mounted at a path with a trailing slash.

use axum::{
    http::{HeaderValue, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};

/// A 307 to the path's last segment with a slash added and the query kept, as a reference
/// relative to the URL the client sent. The client resolves it against its own URL, so the
/// redirect keeps the scheme, the host and the root path it used without reading them from a
/// header, and never turns an `https` URL into an `http` one.
pub(crate) async fn with_slash(uri: Uri) -> Response {
    let segment = uri.path().rsplit('/').next().unwrap_or_default();
    let query = uri
        .query()
        .map(|query| format!("?{query}"))
        .unwrap_or_default();
    let mut response = StatusCode::TEMPORARY_REDIRECT.into_response();
    if let Ok(location) = HeaderValue::try_from(format!("{segment}/{query}")) {
        response.headers_mut().insert(header::LOCATION, location);
    }
    response
}

#[cfg(test)]
mod tests {
    use axum::{Router, body::Body, extract::Request, routing::get};
    use litellm_config::Environment;
    use rstest::rstest;
    use tower::{Layer, ServiceExt};

    use super::*;
    use crate::middleware::root_path;

    async fn location(root_path: &str, request: Request) -> (StatusCode, Option<String>) {
        let app = root_path::layer(root_path::Settings::from_environment(&Environment {
            server_root_path: root_path.to_owned(),
            ..Environment::default()
        }))
        .layer(Router::new().route("/metrics", get(with_slash)));
        let response = app.oneshot(request).await.unwrap();
        (
            response.status(),
            response
                .headers()
                .get(header::LOCATION)
                .map(|location| location.to_str().unwrap().to_owned()),
        )
    }

    #[rstest]
    #[case::with_its_query("", "/metrics?name[]=x", "metrics/?name[]=x")]
    #[case::under_the_root_path("/api", "/api/metrics", "metrics/")]
    #[case::root_path_left_off("/api", "/metrics", "metrics/")]
    #[case::sent_as_an_absolute_url("", "https://gateway/metrics", "metrics/")]
    #[case::with_a_host_header("", "/metrics", "metrics/")]
    #[tokio::test]
    async fn the_redirect_is_relative_to_the_url_the_client_sent(
        #[case] root_path: &str,
        #[case] target: &str,
        #[case] expected: &str,
    ) {
        let request = Request::get(target)
            .header(header::HOST, "gateway:4000")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            location(root_path, request).await,
            (StatusCode::TEMPORARY_REDIRECT, Some(expected.to_owned()))
        );
    }
}
