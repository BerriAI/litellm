use litellm_domain::passthrough::acl::{PassthroughRouteAcl, permits};

fn acl(allowed: Option<&[&str]>, denied: &[&str]) -> PassthroughRouteAcl {
    PassthroughRouteAcl::from_columns(
        allowed.map(|l| l.iter().map(|s| (*s).to_owned()).collect()),
        Some(denied.iter().map(|s| (*s).to_owned()).collect()),
    )
}

#[test]
fn route_acl_denied_beats_allowed_and_empty_allowed_means_all() {
    assert!(permits(&acl(None, &[]), "/any"));
    assert!(permits(&acl(Some(&[]), &[]), "/any"));
    assert!(permits(
        &PassthroughRouteAcl::from_columns(None, None),
        "/any"
    ));
    let only = acl(Some(&["/a", "/b/*"]), &[]);
    assert!(permits(&only, "/a"));
    assert!(permits(&only, "/b"));
    assert!(permits(&only, "/b/c"));
    assert!(!permits(&only, "/c"));
    assert!(!permits(&only, "/a/x"));
    assert!(!permits(&only, "/bc"));
    let both = acl(Some(&["/a", "/b/*"]), &["/a", "/b/secret"]);
    assert!(!permits(&both, "/a"), "denied beats allowed");
    assert!(!permits(&both, "/b/secret"));
    assert!(permits(&both, "/b/open"));
    let deny_only = acl(None, &["/x/*"]);
    assert!(!permits(&deny_only, "/x/y"));
    assert!(permits(&deny_only, "/z"));
}
