use litellm_domain::passthrough::route::{
    HttpMethod, PassthroughRoute, Resolution, RouteError, RouteWarning, resolve, suffix_of,
    warnings, with_registry,
};

use HttpMethod::{Get, Post};

fn builtin(path: &str, methods: &[HttpMethod], sub: bool) -> PassthroughRoute {
    PassthroughRoute::builtin(path, methods, sub).unwrap()
}

fn configured(path: &str, methods: &[HttpMethod], sub: bool) -> PassthroughRoute {
    PassthroughRoute::configured(path, methods, sub).unwrap()
}

#[test]
fn builtin_route_wins_on_same_path_and_overlapping_method_and_warns() {
    let routes = vec![
        builtin("/v1/models", &[Get], false),
        configured("/v1/models", &[Get, Post], false),
    ];
    assert_eq!(
        resolve(&routes, Get, "/v1/models", false),
        Resolution::Builtin
    );
    assert_eq!(
        resolve(&routes, Post, "/v1/models", false),
        Resolution::None,
        "the entry is ignored as a whole, not per method"
    );
    assert_eq!(
        warnings(&routes),
        vec![RouteWarning::ShadowedByBuiltin {
            index: 1,
            path: "/v1/models".to_owned()
        }]
    );
    let disjoint = vec![
        builtin("/v1/models", &[Get], false),
        configured("/v1/models", &[Post], false),
    ];
    assert!(warnings(&disjoint).is_empty());
    assert_eq!(
        resolve(&disjoint, Post, "/v1/models", false),
        Resolution::Configured(1)
    );
    assert_eq!(
        resolve(&disjoint, Get, "/v1/models", false),
        Resolution::Builtin
    );
}

#[test]
fn configured_route_inside_builtin_wildcard_wins_unless_builtin_first() {
    let routes = vec![
        builtin("/openai", &[], true),
        configured("/openai/custom", &[], false),
    ];
    assert_eq!(
        resolve(&routes, Get, "/openai/custom", false),
        Resolution::Configured(1)
    );
    assert_eq!(
        resolve(&routes, Get, "/openai/custom", true),
        Resolution::Builtin
    );
    assert_eq!(
        resolve(&routes, Get, "/openai/other", false),
        Resolution::Builtin
    );
    let exact = vec![
        builtin("/openai/v1/files", &[], false),
        configured("/openai", &[], true),
    ];
    assert_eq!(
        resolve(&exact, Get, "/openai/v1/files", false),
        Resolution::Builtin,
        "a broader registry route does not beat a more specific built-in route"
    );
    assert_eq!(
        resolve(&exact, Get, "/openai/x", false),
        Resolution::Configured(1)
    );
}

#[test]
fn methods_default_and_include_subpath_matching() {
    let plain = configured("/svc", &[], false);
    for m in HttpMethod::DEFAULT {
        assert!(plain.matches(m, "/svc"));
    }
    assert!(!plain.matches(HttpMethod::Head, "/svc"));
    assert!(!plain.matches(HttpMethod::Options, "/svc"));
    assert!(!plain.matches(Get, "/svc/x"));
    let wide = configured("/svc", &[Get], true);
    assert!(wide.matches(Get, "/svc"));
    assert!(wide.matches(Get, "/svc/a/b"));
    assert!(!wide.matches(Get, "/svcx"));
    assert!(!wide.matches(Post, "/svc"));
    assert_eq!(suffix_of(&wide, "/svc/a/b").unwrap(), "/a/b");
    assert_eq!(suffix_of(&wide, "/svc").unwrap(), "");
}

#[test]
fn suffixes_cannot_leave_the_target() {
    let wide = configured("/svc", &[], true);
    for bad in [
        "/svc/../admin",
        "/svc/./x",
        "/svc/%2e%2E/x",
        "/svc/a%2fb",
        "/svc//x",
        "/svc/a\\b",
        "/svc/a%00",
    ] {
        assert_eq!(suffix_of(&wide, bad), Err(RouteError::Suffix), "{bad}");
    }
    assert_eq!(suffix_of(&wide, "/svc/a/").unwrap(), "/a/");
    let exact = configured("/svc", &[], false);
    assert_eq!(suffix_of(&exact, "/svc/a"), Err(RouteError::Suffix));
    for bad in ["svc", "/", "/a/../b", "/a b", "/a?b", "/a%2eb", "/{x}"] {
        assert!(
            PassthroughRoute::configured(bad, &[], false).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn hot_update_removes_routes_not_in_registry() {
    let base = [builtin("/openai", &[], true)];
    let x = configured("/x", &[], false);
    let y = configured("/y", &[], false);
    let before = with_registry(&base, &[x.clone(), y.clone()]);
    assert_eq!(
        resolve(&before, Get, "/x", false),
        Resolution::Configured(1)
    );
    let after = with_registry(&base, std::slice::from_ref(&y));
    assert_eq!(resolve(&after, Get, "/x", false), Resolution::None);
    assert_eq!(resolve(&after, Get, "/y", false), Resolution::Configured(1));
    assert_eq!(
        resolve(&after, Get, "/openai/a", false),
        Resolution::Builtin
    );
}
