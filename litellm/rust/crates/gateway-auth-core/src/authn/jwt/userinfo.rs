use std::iter;

use jiff::Timestamp;
use serde_json::{Map, Value};

use super::{
    Claims, JwtSettings,
    verify::{self, is_internal_claim, ttl, with_issuer_claim_mappings},
};
use crate::{AuthHost, Error, Token, VerifyDenial, identity::jwt::claims::InternalClaim};

/// `get_oidc_userinfo`
pub async fn oidc_userinfo(
    host: &impl AuthHost,
    token: &Token,
    settings: &JwtSettings,
) -> Result<Value, Error> {
    let Some(endpoint) = settings
        .config
        .oidc_userinfo_endpoint
        .as_deref()
        .filter(|endpoint| !endpoint.is_empty())
    else {
        return Err(VerifyDenial::UserinfoNotConfigured.into());
    };
    let cache_key = format!("oidc_userinfo_{}", token.hash());
    if let Some(cached) = host.cached_document(&cache_key).await? {
        return Ok(cached);
    }
    let userinfo = host
        .fetch_userinfo(endpoint, token)
        .await?
        .unwrap_or(Value::Null);
    host.cache_document(
        &cache_key,
        &userinfo,
        ttl(settings.config.oidc_userinfo_cache_ttl),
    )
    .await?;
    Ok(userinfo)
}

/// A verified JWT's claims, plus the claims OIDC UserInfo adds when it is enabled. A token that is
/// not a JWT is `get_oidc_userinfo` alone.
pub(crate) async fn decode(
    host: &impl AuthHost,
    token: &Token,
    settings: &JwtSettings,
    now: Timestamp,
) -> Result<Claims, Error> {
    decode_with_audience(host, token, settings, now, None).await
}

/// `decode` with an optional per-call audience override. When an audience override is supplied,
/// opaque tokens never fall back to UserInfo and fail closed as malformed JWTs.
pub(crate) async fn decode_with_audience(
    host: &impl AuthHost,
    token: &Token,
    settings: &JwtSettings,
    now: Timestamp,
    audience_override: Option<&[String]>,
) -> Result<Claims, Error> {
    if !settings.config.oidc_userinfo_enabled {
        return verify::verify_with_audience(host, token, settings, now, audience_override).await;
    }
    if audience_override.is_none() && !token.is_jwt() {
        let userinfo = oidc_userinfo(host, token, settings).await?;
        return Ok(Claims(match userinfo {
            Value::Object(claims) => claims,
            _ => Map::new(),
        }));
    }
    let Claims(verified) =
        verify::verify_with_audience(host, token, settings, now, audience_override).await?;
    let userinfo =
        Error::absent_unless_declined(oidc_userinfo(host, token, settings).await.map(Some))?;
    Ok(Claims(match userinfo {
        Some(Value::Object(userinfo)) => with_userinfo(token, settings, verified, userinfo),
        _ => verified,
    }))
}

/// The signed claims win, and UserInfo that names another subject adds nothing. The issuer's claim
/// mappings read the added claims too, and their names are kept, since the token does not carry them.
fn with_userinfo(
    token: &Token,
    settings: &JwtSettings,
    verified: Map<String, Value>,
    userinfo: Map<String, Value>,
) -> Map<String, Value> {
    let other_subject = matches!(
        (verified.get("sub"), userinfo.get("sub")),
        (Some(signed), Some(reported)) if signed != reported
    );
    let added: Vec<(String, Value)> = userinfo
        .into_iter()
        .filter(|(claim, _)| {
            !other_subject && !verified.contains_key(claim) && !is_internal_claim(claim)
        })
        .collect();
    if added.is_empty() {
        return verified;
    }
    let names = added
        .iter()
        .map(|(claim, _)| Value::String(claim.clone()))
        .collect();
    with_issuer_claim_mappings(token, settings, verified.into_iter().chain(added).collect())
        .into_iter()
        .chain(iter::once((
            <&str>::from(InternalClaim::UserinfoClaims).to_owned(),
            Value::Array(names),
        )))
        .collect()
}

#[cfg(test)]
mod tests {
    use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use litellm_config::{JwtAuthSettings, JwtIssuerConfig};
    use rstest::{fixture, rstest};
    use serde_json::json;

    use super::*;
    use crate::testing::{ScriptedHost, jwt_crypto_provider};

    const JWKS: &str = "https://idp.example/jwks";
    const AT: Timestamp = Timestamp::constant(1_700_000_000, 0);

    const USERINFO: &str = "https://idp.example/userinfo";
    const USERINFO_KEY: &str =
        "oidc_userinfo_84d3f23da9b5f51b3269566eff05d3fb23607eeef89567f9cd280b90ca0dbc5c";

    #[fixture]
    fn settings() -> JwtSettings {
        JwtSettings::default()
    }

    fn userinfo_settings(settings: JwtSettings, endpoint: Option<&str>) -> JwtSettings {
        JwtSettings {
            config: JwtAuthSettings {
                oidc_userinfo_endpoint: endpoint.map(str::to_owned),
                ..settings.config
            },
            ..settings
        }
    }

    async fn userinfo(
        host: &ScriptedHost,
        token: &str,
        settings: &JwtSettings,
    ) -> Result<Value, Error> {
        oidc_userinfo(host, &Token::new(token), settings).await
    }

    #[rstest]
    #[case::unset(None)]
    #[case::empty(Some(""))]
    #[tokio::test]
    async fn userinfo_needs_an_endpoint(settings: JwtSettings, #[case] endpoint: Option<&str>) {
        let host = ScriptedHost::default();

        let userinfo = userinfo(
            &host,
            "opaque-token",
            &userinfo_settings(settings, endpoint),
        )
        .await;

        assert_eq!(userinfo, Err(VerifyDenial::UserinfoNotConfigured.into()));
        assert!(host.calls().is_empty());
    }

    #[rstest]
    #[tokio::test]
    async fn userinfo_is_fetched_once_then_cached(settings: JwtSettings) {
        let settings = userinfo_settings(settings, Some(USERINFO));
        let host = ScriptedHost {
            userinfo: Some(json!({"sub": "u1"})),
            ..ScriptedHost::default()
        };

        let first = userinfo(&host, "opaque-token", &settings).await;
        let second = userinfo(&host, "opaque-token", &settings).await;

        assert_eq!(
            (first, second),
            (Ok(json!({"sub": "u1"})), Ok(json!({"sub": "u1"})))
        );
        assert_eq!(
            host.calls(),
            [
                format!("get {USERINFO_KEY}"),
                format!("userinfo {USERINFO} opaque-token"),
                format!("set {USERINFO_KEY} 300"),
                format!("get {USERINFO_KEY}"),
            ]
        );
    }

    /// A JWT signed by a key made for this test, and the JWKS that verifies it.
    fn signed_jwt(claims: &Value) -> (Token, Value) {
        let key = Ed25519KeyPair::generate().unwrap();
        let segment = |value: &Value| URL_SAFE_NO_PAD.encode(serde_json::to_vec(value).unwrap());
        let input = format!(
            "{}.{}",
            segment(&json!({"alg": "EdDSA", "kid": "k"})),
            segment(claims)
        );
        let signature = URL_SAFE_NO_PAD.encode(key.sign(input.as_bytes()));
        let jwk = json!({
            "kty": "OKP",
            "kid": "k",
            "crv": "Ed25519",
            "x": URL_SAFE_NO_PAD.encode(key.public_key()),
        });
        (
            Token::new(format!("{input}.{signature}")),
            json!({"keys": [jwk]}),
        )
    }

    fn jwt_settings(enabled: bool, endpoint: Option<&str>) -> JwtSettings {
        jwt_crypto_provider();
        JwtSettings {
            config: JwtAuthSettings {
                oidc_userinfo_enabled: enabled,
                oidc_userinfo_endpoint: endpoint.map(str::to_owned),
                ..JwtAuthSettings::default()
            },
            public_key_urls: vec![JWKS.to_owned()],
            ..JwtSettings::default()
        }
    }

    fn idp(jwks: Value, userinfo: Option<Value>) -> ScriptedHost {
        ScriptedHost {
            fetched: [(JWKS.to_owned(), Some(jwks))].into(),
            userinfo,
            ..ScriptedHost::default()
        }
    }

    fn userinfo_fetches(host: &ScriptedHost) -> usize {
        host.calls()
            .iter()
            .filter(|call| call.starts_with("userinfo "))
            .count()
    }

    #[rstest]
    #[case::adds_claims_the_jwt_lacks(
        json!({"sub": "u1", "groups": ["t1"], "email": "u1@idp.example"}),
        json!({
            "sub": "u1",
            "email": "signed@idp.example",
            "groups": ["t1"],
            "_litellm_userinfo_claims": ["groups"],
        })
    )]
    #[case::another_subject_adds_nothing(
        json!({"sub": "u2", "groups": ["t1"]}),
        json!({"sub": "u1", "email": "signed@idp.example"})
    )]
    #[case::internal_claims_are_not_taken(
        json!({"_litellm_user_id": "admin", "_litellm_userinfo_claims": ["email"]}),
        json!({"sub": "u1", "email": "signed@idp.example"})
    )]
    #[case::not_an_object(json!(["t1"]), json!({"sub": "u1", "email": "signed@idp.example"}))]
    #[tokio::test]
    async fn a_verified_jwt_gains_the_claims_userinfo_adds(
        #[case] userinfo: Value,
        #[case] expected: Value,
    ) {
        let (token, jwks) = signed_jwt(&json!({"sub": "u1", "email": "signed@idp.example"}));
        let host = idp(jwks, Some(userinfo));

        let claims = decode(&host, &token, &jwt_settings(true, Some(USERINFO)), AT).await;

        assert_eq!(claims.map(|claims| Value::Object(claims.0)), Ok(expected));
        assert_eq!(userinfo_fetches(&host), 1);
    }

    #[rstest]
    #[tokio::test]
    async fn an_issuer_maps_the_claims_userinfo_adds() {
        const ISSUER: &str = "https://idp.example";
        let (token, jwks) = signed_jwt(&json!({"iss": ISSUER, "sub": "u1"}));
        let host = idp(jwks, Some(json!({"sub": "u1", "groups": ["t1"]})));
        let settings = jwt_settings(true, Some(USERINFO));
        let settings = JwtSettings {
            config: JwtAuthSettings {
                issuers: Some(Box::new([JwtIssuerConfig {
                    issuer: ISSUER.to_owned(),
                    jwks_url: Some(JWKS.to_owned()),
                    disable_audience_validation: true,
                    team_ids_jwt_field: Some("groups".into()),
                    ..JwtIssuerConfig::default()
                }])),
                ..settings.config
            },
            ..settings
        };

        let claims = decode(&host, &token, &settings, AT).await;

        assert_eq!(
            claims.map(|claims| Value::Object(claims.0)),
            Ok(json!({
                "iss": ISSUER,
                "sub": "u1",
                "groups": ["t1"],
                "_litellm_jwt_issuer": ISSUER,
                "_litellm_team_ids": ["t1"],
                "_litellm_userinfo_claims": ["groups"],
            }))
        );
    }

    #[rstest]
    #[case::disabled(false, Some(USERINFO))]
    #[case::no_endpoint(true, None)]
    #[tokio::test]
    async fn a_jwt_is_verified_alone_without_userinfo_to_ask(
        #[case] enabled: bool,
        #[case] endpoint: Option<&str>,
    ) {
        let (token, jwks) = signed_jwt(&json!({"sub": "u1"}));
        let host = idp(jwks, Some(json!({"groups": ["t1"]})));

        let claims = decode(&host, &token, &jwt_settings(enabled, endpoint), AT).await;

        assert_eq!(
            claims.map(|claims| Value::Object(claims.0)),
            Ok(json!({"sub": "u1"}))
        );
        assert_eq!(userinfo_fetches(&host), 0);
    }

    #[rstest]
    #[tokio::test]
    async fn a_jwt_that_fails_verification_never_reaches_userinfo() {
        let (token, _) = signed_jwt(&json!({"sub": "u1"}));
        let (_, other_jwks) = signed_jwt(&json!({"sub": "u1"}));
        let host = idp(other_jwks, Some(json!({"groups": ["t1"]})));

        let claims = decode(&host, &token, &jwt_settings(true, Some(USERINFO)), AT).await;

        assert!(
            matches!(claims, Err(Error::Jwt(_))),
            "an unverified token was accepted: {claims:?}"
        );
        assert_eq!(userinfo_fetches(&host), 0);
    }

    #[tokio::test]
    async fn decode_with_audience_rejects_opaque_token_even_when_userinfo_enabled() {
        let settings = jwt_settings(true, Some(USERINFO));
        let host = ScriptedHost {
            userinfo: Some(json!({"sub": "u1"})),
            ..ScriptedHost::default()
        };
        let override_aud = vec!["api://att-billing-mcp".to_owned()];

        let denial = decode_with_audience(
            &host,
            &Token::new("opaque-token"),
            &settings,
            Timestamp::UNIX_EPOCH,
            Some(&override_aud),
        )
        .await
        .unwrap_err();

        assert!(matches!(
            denial,
            Error::Jwt(crate::JwtDenial::Verify(VerifyDenial::Malformed(_)))
        ));
        assert!(host.calls().is_empty());
    }
}
