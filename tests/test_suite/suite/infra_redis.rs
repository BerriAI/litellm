//! `litellm-infra-redis` against the shared local Redis (7.0 commands only, keys under the
//! `TestRedis` prefix) and, when configured, a real Redis Cluster.

use std::time::{Duration, Instant};

use litellm_infra_redis::keys::hash_tag;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisConfig, RedisError, RedisMode, RedisStatus, Script,
};
use litellm_test_suite::env::TestEnv;
use litellm_test_suite::live;
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;

fn single_config() -> RedisConfig {
    let url = TestEnv::get().unwrap().redis_url.clone();
    RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(url),
    })
}

async fn wait_up(client: &RedisClient) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while client.status() != RedisStatus::Up {
        assert!(Instant::now() < deadline, "client never came up");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A script whose source (and so its SHA1) is unique to `tag`, so the server has never seen it.
fn unique_script(tag: &str, body: &str) -> Script {
    let lua: &'static str = Box::leak(format!("-- {tag}\n{body}").into_boxed_str());
    Script::new(lua)
}

async fn script_known(raw: &mut redis::aio::MultiplexedConnection, script: &Script) -> bool {
    let known: Vec<bool> = redis::cmd("SCRIPT")
        .arg("EXISTS")
        .arg(script.sha1())
        .query_async(raw)
        .await
        .unwrap();
    known[0]
}

#[test]
fn scoped_keys_follow_keyspace_and_share_hash_tag() {
    let t = TestRedis::new("infra_redis_keys").unwrap();
    let ks = KeySpace::new(t.prefix());
    let rl = ks.scoped("rl", "key", "01J", &["60"]);
    let conc = ks.scoped("conc", "key", "01J", &[]);
    assert_eq!(rl, format!("{}rl:{{key:01J}}:60", t.prefix()));
    assert_eq!(conc, format!("{}conc:{{key:01J}}", t.prefix()));
    assert_eq!(hash_tag(&rl), Some("key:01J"));
    assert_eq!(hash_tag(&rl), hash_tag(&conc));
    let other = ks.scoped("rl", "key", "02K", &["60"]);
    assert_ne!(hash_tag(&rl), hash_tag(&other));
    assert_eq!(
        ks.scoped("a", "s", "i", &["x", "y"]),
        format!("{}a:{{s:i}}:x:y", t.prefix())
    );
}

#[test]
fn hash_tag_follows_the_redis_rule() {
    assert_eq!(hash_tag("plain"), None);
    assert_eq!(hash_tag("a{tag}b"), Some("tag"));
    assert_eq!(
        hash_tag("a{}b{tag}"),
        None,
        "empty first tag disables hashing"
    );
    assert_eq!(hash_tag("a{{x}y}"), Some("{x"));
    assert_eq!(hash_tag("a{open"), None);
    assert_eq!(hash_tag("a}b{c}"), Some("c"));
}

#[tokio::test]
async fn multi_key_script_with_different_tags_is_rejected_before_send() {
    let t = TestRedis::new("infra_redis_crossslot").unwrap();
    let client = RedisClient::connect_lazy(single_config());
    wait_up(&client).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let script = unique_script(t.prefix(), "return #KEYS");
    let keys = vec![
        ks.scoped("rl", "key", "A", &[]),
        ks.scoped("rl", "key", "B", &[]),
    ];

    // `INFO commandstats` is server-global (other tests and projects run EVALSHA too), so
    // "not sent" is proven on this script's own SHA1: had EVALSHA reached the server, the
    // client's NOSCRIPT recovery would have SCRIPT LOADed it.
    let rejected = client.eval(&script, &keys, &[]).await;

    assert_eq!(rejected, Err(RedisError::CrossSlot { keys: keys.clone() }));
    assert!(
        !script_known(&mut raw, &script).await,
        "the script reached the server"
    );

    let untagged = vec![format!("{}x", t.prefix()), format!("{}y", t.prefix())];
    assert!(matches!(
        client.eval(&script, &untagged, &[]).await,
        Err(RedisError::CrossSlot { .. })
    ));
    let same_tag = vec![
        ks.scoped("rl", "key", "A", &["1"]),
        ks.scoped("conc", "key", "A", &[]),
    ];
    assert_eq!(
        client.eval(&script, &same_tag, &[]).await,
        Ok(redis::Value::Int(2))
    );
}

#[tokio::test]
async fn evalsha_reloads_unknown_script_and_returns_the_same_result() {
    let t = TestRedis::new("infra_redis_noscript").unwrap();
    let client = RedisClient::connect_lazy(single_config());
    wait_up(&client).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let script = unique_script(t.prefix(), "return redis.call('INCRBY', KEYS[1], ARGV[1])");
    let keys = vec![ks.scoped("c", "key", "A", &[])];
    let args = vec![b"5".to_vec()];

    // The server has never seen this script: EVALSHA answers NOSCRIPT, the client must
    // SCRIPT LOAD and retry once.
    assert!(!script_known(&mut raw, &script).await);
    let first = client.eval(&script, &keys, &args).await.unwrap();
    assert!(script_known(&mut raw, &script).await);
    let second = client.eval(&script, &keys, &args).await.unwrap();

    assert_eq!(first, redis::Value::Int(5));
    assert_eq!(second, redis::Value::Int(10));
}

#[tokio::test]
async fn script_errors_are_command_errors_and_keep_the_client_up() {
    let t = TestRedis::new("infra_redis_script_err").unwrap();
    let client = RedisClient::connect_lazy(single_config());
    wait_up(&client).await;
    let ks = KeySpace::new(t.prefix());
    let script = unique_script(t.prefix(), "return redis.call('NO_SUCH_COMMAND')");

    let failed = client
        .eval(&script, &[ks.scoped("c", "key", "A", &[])], &[])
        .await;

    assert!(matches!(failed, Err(RedisError::Command(_))), "{failed:?}");
    assert_eq!(client.status(), RedisStatus::Up);
    client.ping().await.unwrap();
}

#[tokio::test]
async fn reconnects_after_client_kill() {
    let t = TestRedis::new("infra_redis_kill").unwrap();
    let client = RedisClient::connect_lazy(single_config());
    wait_up(&client).await;
    client.ping().await.unwrap();
    let id = client.connection_id().await.unwrap();
    let mut raw = t.connection().await.unwrap();
    let killed: i64 = redis::cmd("CLIENT")
        .arg("KILL")
        .arg("ID")
        .arg(id)
        .query_async(&mut raw)
        .await
        .unwrap();
    assert_eq!(killed, 1);

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match client.ping().await {
            Ok(_) => break,
            Err(err) => {
                assert!(matches!(err, RedisError::Down), "{err:?}");
                assert!(Instant::now() < deadline, "no ping succeeded within 5s");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
    assert_eq!(client.status(), RedisStatus::Up);
    assert_ne!(client.connection_id().await.unwrap(), id);
}

#[tokio::test]
async fn unreachable_redis_reports_down_without_blocking() {
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let password = "pw-must-not-leak";
    let cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://:{password}@127.0.0.1:{port}")),
    });

    let started = Instant::now();
    let client = RedisClient::connect_lazy(cfg.clone());
    assert!(
        started.elapsed() < Duration::from_millis(100),
        "connect_lazy blocked"
    );

    let deadline = Instant::now() + Duration::from_secs(1);
    let error = loop {
        if let RedisStatus::Down { error, .. } = client.status()
            && error != "not connected yet"
        {
            break error;
        }
        assert!(
            Instant::now() < deadline,
            "no connect failure reported within 1s"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert!(!error.contains(password), "{error}");
    assert_eq!(client.ping().await, Err(RedisError::Down));
    let script = Script::new("return 1");
    assert_eq!(client.eval(&script, &[], &[]).await, Err(RedisError::Down));
    for text in [format!("{client:?}"), format!("{cfg:?}")] {
        assert!(!text.contains(password), "{text}");
    }
}

#[tokio::test]
async fn backoff_keeps_the_original_outage_start() {
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let client = RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    }));
    let RedisStatus::Down { since: first, .. } = client.status() else {
        panic!("a fresh unreachable client must be down");
    };
    tokio::time::sleep(Duration::from_millis(1300)).await;
    let RedisStatus::Down { since: later, .. } = client.status() else {
        panic!("still unreachable");
    };
    assert_eq!(first, later);
}

#[tokio::test]
async fn cluster_keys_with_same_tag_land_in_one_slot() {
    let Some(env) = live::require(
        "infra_redis::cluster_keys_with_same_tag_land_in_one_slot",
        &["LITELLM_TEST_REDIS_CLUSTER_URLS"],
    )
    .unwrap() else {
        return;
    };
    let urls: Vec<String> = env["LITELLM_TEST_REDIS_CLUSTER_URLS"]
        .split(',')
        .map(|url| url.trim().to_owned())
        .collect();
    let t = TestRedis::new("infra_redis_cluster").unwrap();
    let ks = KeySpace::new(t.prefix());
    let keys = vec![
        ks.scoped("rl", "key", "C1", &["60"]),
        ks.scoped("conc", "key", "C1", &[]),
        ks.scoped("spend", "key", "C1", &["day"]),
    ];
    let cluster = redis::cluster::ClusterClient::new(urls.clone()).unwrap();
    let mut raw = cluster.get_async_connection().await.unwrap();
    let mut slots = Vec::new();
    for key in &keys {
        let slot: i64 = redis::cmd("CLUSTER")
            .arg("KEYSLOT")
            .arg(key)
            .query_async(&mut raw)
            .await
            .unwrap();
        slots.push(slot);
    }
    assert!(slots.windows(2).all(|pair| pair[0] == pair[1]), "{slots:?}");

    let client = RedisClient::connect_lazy(RedisConfig::new(RedisMode::Cluster {
        urls: urls.into_iter().map(SecretValue::new).collect(),
    }));
    wait_up(&client).await;
    let script = unique_script(
        t.prefix(),
        "for _, k in ipairs(KEYS) do redis.call('INCR', k) end return #KEYS",
    );
    assert_eq!(
        client.eval(&script, &keys, &[]).await,
        Ok(redis::Value::Int(3))
    );
    for key in &keys {
        let value: i64 = redis::cmd("GET")
            .arg(key)
            .query_async(&mut raw)
            .await
            .unwrap();
        assert_eq!(value, 1);
        redis::cmd("DEL")
            .arg(key)
            .query_async::<i64>(&mut raw)
            .await
            .unwrap();
    }
}
