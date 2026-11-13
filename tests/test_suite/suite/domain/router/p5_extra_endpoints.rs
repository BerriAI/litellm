use std::collections::BTreeSet;

use litellm_domain::router::policy::{
    DeploymentParams, Endpoint, PolicyError, check_extra_endpoints,
};
use litellm_domain::usage::detail::EndpointFamily;
use url::Url;

fn with_extra(families: &[EndpointFamily]) -> DeploymentParams {
    DeploymentParams {
        extra_endpoints: families.iter().copied().collect::<BTreeSet<_>>(),
        ..DeploymentParams::default()
    }
}

#[test]
fn extra_endpoint_without_price_is_rejected() {
    let params = with_extra(&[EndpointFamily::Images, EndpointFamily::Rerank]);
    let priced = |family| family == EndpointFamily::Images;
    assert_eq!(
        check_extra_endpoints(&params, &priced),
        Err(PolicyError::ExtraEndpointUnpriced(EndpointFamily::Rerank))
    );
}

#[test]
fn extra_endpoint_priced_by_override_is_accepted() {
    let params = with_extra(&[EndpointFamily::Images, EndpointFamily::Rerank]);
    assert_eq!(check_extra_endpoints(&params, &|_| true), Ok(()));
    assert_eq!(
        check_extra_endpoints(&DeploymentParams::default(), &|_| false),
        Ok(()),
        "no extra endpoint, nothing to price"
    );
}

#[test]
fn extra_endpoint_requires_price_and_url_policy() {
    let params = with_extra(&[EndpointFamily::Images]);
    assert_eq!(check_extra_endpoints(&params, &|_| true), Ok(()));
    let internal = Endpoint::Url {
        base_url: Url::parse("http://127.0.0.1:8080/v1").unwrap(),
    };
    assert_eq!(internal.validate(false), Err(PolicyError::InternalAddress));
    assert_eq!(internal.validate(true), Ok(()));
}
