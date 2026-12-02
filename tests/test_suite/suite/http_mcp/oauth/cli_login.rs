//! The CLI login of the authorization server (design §8.10.12, §8.27.1; appendix A.2 g24
//! `/sso/cli/start`, `/sso/cli/complete/{login_id}`, `/sso/cli/poll/{key_id}`): the device flow
//! over the real routes. The legacy start is `POST /oauth/device_authorization`, the legacy
//! complete is the signed-in user's decision at `POST /authorize/device`, the legacy poll is the
//! device grant of `POST /token`.

use super::*;

const FORM: &str = "application/x-www-form-urlencoded";

async fn register_client(app: &Router) -> String {
    let registered = call(
        app,
        "POST",
        "/register",
        PEER,
        &[],
        Some(registration_body()),
    )
    .await;
    registered.body["client_id"].as_str().unwrap().to_owned()
}

async fn start(app: &Router, client: &str) -> Reply {
    call(
        app,
        "POST",
        "/oauth/device_authorization",
        PEER,
        &[],
        Some((FORM, format!("client_id={client}"))),
    )
    .await
}

async fn poll(app: &Router, client: &str, device_code: &str) -> Reply {
    call(
        app,
        "POST",
        "/token",
        PEER,
        &[],
        Some((
            FORM,
            format!(
                "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Adevice_code&client_id={client}&device_code={device_code}"
            ),
        )),
    )
    .await
}

async fn decide(app: &Router, user_code: &str, decision: &str, signed_in: bool) -> Reply {
    let headers: &[(&str, &str)] = if signed_in { &[SESSION] } else { &[] };
    call(
        app,
        "POST",
        "/authorize/device",
        PEER,
        headers,
        Some((
            FORM,
            format!("csrf=x&user_code={user_code}&decision={decision}"),
        )),
    )
    .await
}

#[tokio::test]
async fn cli_contract_names_the_device_and_token_endpoints() {
    let (app, _) = app_for(BASE, 100, &[]);
    let contract = get(&app, "/.well-known/litellm-cli-auth").await;
    assert_eq!(contract.status, StatusCode::OK);
    assert_eq!(contract.body["contract_version"], json!(1));
    assert!(
        contract.body["device_authorization_endpoint"]
            .as_str()
            .unwrap()
            .ends_with("/oauth/device_authorization")
    );
    assert!(
        contract.body["token_endpoint"]
            .as_str()
            .unwrap()
            .ends_with("/token")
    );
    assert_eq!(
        contract.body["code_challenge_methods_supported"],
        json!(["S256"])
    );
}

#[tokio::test]
async fn device_login_over_http_is_polled_pending_approved_then_redeemed_once() {
    let user = UserId::new(Ulid::new());
    // An approval binds the key to one of the user's teams; a user with none is refused.
    let (app, rig) = app_over_teams(
        rig(),
        BASE,
        100,
        &[],
        LoggedIn(user),
        None,
        vec![team("one")],
    );
    let client = register_client(&app).await;
    let started = start(&app, &client).await;
    assert_eq!(started.status, StatusCode::OK);
    let device_code = started.body["device_code"].as_str().unwrap().to_owned();
    let user_code = started.body["user_code"].as_str().unwrap().to_owned();
    assert_eq!(user_code.len(), 9);
    assert!(started.body["verification_uri"].as_str().is_some());
    assert!(started.body["interval"].as_u64().unwrap() > 0);

    let too_fast = poll(&app, &client, &device_code).await;
    assert_eq!(too_fast.body["error"], "slow_down");
    rig.clock.advance(Duration::from_secs(11));
    let pending = poll(&app, &client, &device_code).await;
    assert_eq!(pending.body["error"], "authorization_pending");

    let anonymous = get(&app, "/authorize/device").await;
    assert!(anonymous.status.is_redirection());
    let to = anonymous.headers.get("location").unwrap().to_str().unwrap();
    assert!(to.starts_with("/login?return_to="), "{to}");

    let approved = decide(&app, &user_code, "approve", true).await;
    assert_eq!(approved.status, StatusCode::OK);
    let spent = decide(&app, &user_code, "approve", true).await;
    assert_ne!(spent.status, StatusCode::OK, "a typed code is spent once");

    rig.clock.advance(Duration::from_secs(11));
    let issued = poll(&app, &client, &device_code).await;
    assert_eq!(issued.status, StatusCode::OK);
    assert!(issued.body["access_token"].as_str().is_some());
    let scope = issued.body["scope"].as_str().unwrap();
    assert!(scope.contains("admin:write") && !scope.contains("litellm:llm"));

    rig.clock.advance(Duration::from_secs(11));
    let again = poll(&app, &client, &device_code).await;
    assert_eq!(again.body["error"], "invalid_grant");
}

#[tokio::test]
async fn device_decision_without_a_session_is_refused_and_a_denial_ends_the_login() {
    let user = UserId::new(Ulid::new());
    let (app, rig) = app_with(BASE, 100, &[], LoggedIn(user));
    let client = register_client(&app).await;
    let started = start(&app, &client).await;
    let device_code = started.body["device_code"].as_str().unwrap().to_owned();
    let user_code = started.body["user_code"].as_str().unwrap().to_owned();

    let unsigned = decide(&app, &user_code, "approve", false).await;
    assert_ne!(unsigned.status, StatusCode::OK);
    rig.clock.advance(Duration::from_secs(11));
    let still_pending = poll(&app, &client, &device_code).await;
    assert_eq!(still_pending.body["error"], "authorization_pending");

    let denied = decide(&app, &user_code, "deny", true).await;
    assert_eq!(denied.status, StatusCode::OK);
    rig.clock.advance(Duration::from_secs(11));
    let refused = poll(&app, &client, &device_code).await;
    assert_eq!(refused.body["error"], "access_denied");
}

#[tokio::test]
async fn device_start_refuses_a_missing_client_and_a_scope_beyond_the_cli_grant() {
    let (app, _) = app_for(BASE, 100, &[]);
    let no_client = call(
        &app,
        "POST",
        "/oauth/device_authorization",
        PEER,
        &[],
        Some((FORM, String::new())),
    )
    .await;
    assert_eq!(no_client.body["error"], "invalid_client");
    let client = register_client(&app).await;
    let inference = call(
        &app,
        "POST",
        "/oauth/device_authorization",
        PEER,
        &[],
        Some((FORM, format!("client_id={client}&scope=litellm%3Allm"))),
    )
    .await;
    assert_eq!(inference.body["error"], "invalid_scope");
}
