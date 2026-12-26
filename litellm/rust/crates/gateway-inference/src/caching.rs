use std::{collections::HashMap, sync::Arc, time::Duration};

use axum::http::{HeaderMap, header::CACHE_CONTROL};

use litellm_cache_response::{CacheOptions, CachePolicy, CacheScope, ResponseCacheService};
use litellm_gateway_auth::Authenticated;
use litellm_gateway_auth_core::{
    Caller, Credential, DATABASE_UNAVAILABLE_KEY, Rows, StoredKey, Token,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::BodyError;

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Controls {
    #[serde(rename = "no-cache")]
    no_cache: bool,
    #[serde(rename = "no-store")]
    no_store: bool,
    ttl: Option<f64>,
    #[serde(rename = "s-maxage", alias = "s-max-age")]
    max_age: Option<f64>,
}

type Prepared = (Map<String, Value>, CacheOptions);

/// The params Python keys a cached answer by that never reach the provider, so the request sent
/// there does not tell them apart.
const KEYED_PARAMS: [&str; 2] = ["user", "safety_identifier"];

/// The `Cache-Control` directives the proxy turns into cache controls.
const HEADER_CONTROLS: [&str; 2] = ["no-cache", "no-store"];

/// The response cache a gateway serves calls from, and the most `messages` a call it looks up or
/// stores may send, as `Cache.max_messages` limits it. `None` is no limit.
#[derive(Clone)]
pub struct ResponseCaching {
    pub service: Arc<dyn ResponseCacheService>,
    pub max_messages: Option<i64>,
}

impl ResponseCaching {
    /// Whether a call with `body` is looked up and stored. A body whose `messages` is not a list
    /// counts none, as `_request_message_count` counts it.
    pub(crate) fn takes(&self, body: &Map<String, Value>) -> bool {
        let sent = body
            .get("messages")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        self.max_messages
            .is_none_or(|limit| i64::try_from(sent).is_ok_and(|sent| sent <= limit))
    }
}

/// Whose answers a cached answer may be served to. A key is named by the hash its row is stored
/// under, so every credential that stands for one key shares its answers. A JWT that acts as
/// itself is named by its verified claims, so only that token shares them. Callers served while
/// the database is unavailable are one caller, apart from every other. A body that sends one of
/// [`KEYED_PARAMS`] shares them only with a body that sends the same.
fn scope<R: Rows<Key: StoredKey>>(caller: &Caller<R>, body: &Map<String, Value>) -> String {
    let (authority, id) = match (&caller.credential, caller.hash()) {
        (Credential::Jwt { jwt, .. }, _) => {
            let claims = Value::Object(jwt.claims.clone()).to_string();
            ("litellm:jwt", Token::new(claims).hash().as_str().to_owned())
        }
        (Credential::DatabaseUnavailable, _) => (
            "litellm:database-unavailable",
            DATABASE_UNAVAILABLE_KEY.to_owned(),
        ),
        (_, Some(hash)) => ("litellm:virtual-key", hash.as_str().to_owned()),
        (_, None) => ("litellm:master-key", "master".to_owned()),
    };
    let sent: Map<String, Value> = KEYED_PARAMS
        .into_iter()
        .filter_map(|param| Some((param.to_owned(), body.get(param)?.clone())))
        .filter(|(_, value)| !value.is_null())
        .collect();
    match sent.is_empty() {
        true => serde_json::json!([authority, id, id]),
        false => serde_json::json!([authority, id, id, sent]),
    }
    .to_string()
}

pub(crate) fn prepare<R: Rows<Key: StoredKey>>(
    identity: &Authenticated<R>,
    headers: &HeaderMap,
    body: Map<String, Value>,
) -> Result<Prepared, BodyError> {
    let controls = match body.get("cache").filter(|value| !value.is_null()) {
        Some(Value::Object(sent)) => Value::Object(
            header_controls(headers)
                .into_iter()
                .chain(sent.clone())
                .collect(),
        ),
        Some(sent) => sent.clone(),
        None => Value::Object(header_controls(headers)),
    };
    let controls: Controls = serde_json::from_value(controls).map_err(BodyError::CacheControls)?;
    let caching: Option<bool> = body
        .get("caching")
        .filter(|value| !value.is_null())
        .map(|value| serde_json::from_value(value.clone()))
        .transpose()
        .map_err(BodyError::Caching)?;
    let options = CacheOptions {
        policy: CachePolicy {
            caching,
            no_cache: controls.no_cache,
            no_store: controls.no_store,
            ttl: controls.ttl.map(duration).transpose()?,
            max_age: controls.max_age.map(duration).transpose()?,
        },
        scope: CacheScope::Isolated(scope(identity, &body)),
    };
    Ok((
        body.into_iter()
            .filter(|(name, _)| !matches!(name.as_str(), "cache" | "caching"))
            .collect(),
        options,
    ))
}

/// `no-cache` and `no-store` as `_header_cache_controls` reads them from the first
/// `Cache-Control` header: a directive named in any case, set when it has no value or a non-empty
/// one, the last of the same name winning.
fn header_controls(headers: &HeaderMap) -> Map<String, Value> {
    let Some(header) = headers.get(CACHE_CONTROL) else {
        return Map::new();
    };
    let directives: HashMap<String, bool> = String::from_utf8_lossy(header.as_bytes())
        .split(',')
        .filter_map(|directive| {
            let (name, value) = match directive.split_once('=') {
                Some((name, value)) => (name, Some(value)),
                None => (directive, None),
            };
            let name = name.trim().to_lowercase();
            let set = value.is_none_or(|value| !value.trim().is_empty());
            (!name.is_empty()).then_some((name, set))
        })
        .collect();
    HEADER_CONTROLS
        .into_iter()
        .filter(|control| directives.get(*control) == Some(&true))
        .map(|control| (control.to_owned(), Value::Bool(true)))
        .collect()
}

fn duration(seconds: f64) -> Result<Duration, BodyError> {
    match Duration::try_from_secs_f64(seconds) {
        Ok(duration) if !duration.is_zero() => Ok(duration),
        Ok(_) => Err(BodyError::CacheDuration(None)),
        Err(error) => Err(BodyError::CacheDuration(Some(error))),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support::{Held, jwt, key};

    #[rstest]
    #[case::the_master_key(
        Caller::master_key(None),
        r#"["litellm:master-key","master","master"]"#
    )]
    #[case::every_caller_served_while_the_database_is_unavailable(
        Caller::database_unavailable(),
        r#"["litellm:database-unavailable","failed-to-connect-to-db","failed-to-connect-to-db"]"#
    )]
    #[case::a_key_by_its_stored_hash(
        key("stored", false),
        r#"["litellm:virtual-key","stored","stored"]"#
    )]
    fn each_caller_is_served_only_its_own_cached_answers(
        #[case] caller: Caller<Held>,
        #[case] expected: &str,
    ) {
        assert_eq!(scope(&caller, &Map::new()), expected);
    }

    fn in_scope(caller: &Caller<Held>) -> String {
        scope(caller, &Map::new())
    }

    #[rstest]
    #[case::the_same_user(json!({"user": "a"}), json!({"user": "a"}), true)]
    #[case::another_user(json!({"user": "a"}), json!({"user": "b"}), false)]
    #[case::no_user(json!({"user": "a"}), json!({}), false)]
    #[case::a_null_user(json!({"user": null}), json!({}), true)]
    #[case::another_safety_identifier(
        json!({"safety_identifier": "a"}),
        json!({"safety_identifier": "b"}),
        false
    )]
    #[case::the_same_name_in_another_param(
        json!({"user": "a"}),
        json!({"safety_identifier": "a"}),
        false
    )]
    #[case::another_litellm_metadata_user(
        json!({"litellm_metadata": {"user": "a"}}),
        json!({"litellm_metadata": {"user": "b"}}),
        true
    )]
    fn a_cached_answer_is_shared_only_under_the_same_keyed_params(
        #[case] first: Value,
        #[case] second: Value,
        #[case] shared: bool,
    ) {
        let [first, second] = [first, second]
            .map(|body| scope(&Caller::<Held>::master_key(None), body.as_object().unwrap()));
        assert_eq!(first == second, shared);
    }

    #[test]
    fn a_jwt_shares_cached_answers_only_with_the_same_token() {
        let alice = in_scope(&jwt(serde_json::json!({"sub": "alice", "exp": 1})));
        let [_, claims_hash, _]: [String; 3] = serde_json::from_str(&alice).unwrap();

        let scopes = [
            in_scope(&jwt(serde_json::json!({"sub": "alice", "exp": 1}))),
            in_scope(&jwt(serde_json::json!({"sub": "alice", "exp": 2}))),
            in_scope(&jwt(serde_json::json!({"sub": "bob", "exp": 1}))),
            in_scope(&Caller::<Held>::master_key(None)),
            in_scope(&key(&claims_hash, false)),
        ]
        .map(|other| other == alice);

        assert_eq!(scopes, [true, false, false, false, false]);
    }
}
