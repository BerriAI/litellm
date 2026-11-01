//! `litellm-infra-redis` against the shared local Redis (7.0 commands only, keys under the
//! `TestRedis` prefix) and, when configured, a real Redis Cluster.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
    let script = Script::new("return redis.call('NO_SUCH_COMMAND')");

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

fn closed_loopback_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn assert_no_credential(text: &str, forms: &[&str]) {
    for form in forms {
        assert!(!text.contains(form), "`{form}` leaked into `{text}`");
    }
}

async fn first_connect_error(client: &RedisClient, within: Duration) -> String {
    let deadline = Instant::now() + within;
    loop {
        if let RedisStatus::Down { error, .. } = client.status()
            && error != "not connected yet"
        {
            return error;
        }
        assert!(Instant::now() < deadline, "no connect failure reported");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

const PERCENT_FORMS: [&str; 4] = ["p@ss/w0rd", "p%40ss%2Fw0rd", "p%40ss%2fw0rd", "nouser-xyz"];

#[tokio::test]
async fn percent_encoded_credentials_never_leak_when_unreachable() {
    let port = closed_loopback_port();
    let cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://nouser-xyz:p%40ss%2Fw0rd@127.0.0.1:{port}")),
    });
    let client = RedisClient::connect_lazy(cfg.clone());

    let error = first_connect_error(&client, Duration::from_secs(2)).await;

    assert_eq!(error, "connection refused");
    for text in [
        error,
        format!("{:?}", client.status()),
        format!("{client:?}"),
        format!("{cfg:?}"),
    ] {
        assert_no_credential(&text, &PERCENT_FORMS);
    }
}

#[tokio::test]
async fn percent_encoded_credentials_never_leak_when_the_server_rejects_auth() {
    // AUTH with an unknown user fails with WRONGPASS; nothing on the server changes.
    let base = url::Url::parse(&TestEnv::get().unwrap().redis_url).unwrap();
    let host = base.host_str().unwrap();
    let port = base.port().unwrap_or(6379);
    let client = RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://nouser-xyz:p%40ss%2Fw0rd@{host}:{port}")),
    }));

    let error = first_connect_error(&client, Duration::from_secs(3)).await;

    assert_no_credential(&error, &PERCENT_FORMS);
    assert_no_credential(&format!("{client:?}"), &PERCENT_FORMS);
    assert_eq!(client.ping().await, Err(RedisError::Down));
}

/// Loopback TCP proxy to the real Redis whose forwarding can be switched to drop every byte
/// without closing any socket (a silent partition).
struct BlackholeProxy {
    addr: SocketAddr,
    blackhole: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

impl BlackholeProxy {
    fn start(upstream: SocketAddr) -> BlackholeProxy {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let proxy = BlackholeProxy {
            addr: listener.local_addr().unwrap(),
            blackhole: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(AtomicBool::new(false)),
        };
        let (blackhole, stop) = (proxy.blackhole.clone(), proxy.stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((client, _)) => {
                        let Ok(server) = TcpStream::connect(upstream) else {
                            continue;
                        };
                        client.set_nonblocking(false).unwrap();
                        for (from, to) in [
                            (client.try_clone().unwrap(), server.try_clone().unwrap()),
                            (server, client),
                        ] {
                            let (blackhole, stop) = (blackhole.clone(), stop.clone());
                            std::thread::spawn(move || pump(from, to, &blackhole, &stop));
                        }
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            }
        });
        proxy
    }

    fn set_blackhole(&self, on: bool) {
        self.blackhole.store(on, Ordering::Relaxed);
    }
}

impl Drop for BlackholeProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn pump(mut from: TcpStream, mut to: TcpStream, blackhole: &AtomicBool, stop: &AtomicBool) {
    from.set_read_timeout(Some(Duration::from_millis(50)))
        .unwrap();
    let mut buf = [0u8; 4096];
    while !stop.load(Ordering::Relaxed) {
        match from.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => {
                if !blackhole.load(Ordering::Relaxed) && to.write_all(&buf[..n]).is_err() {
                    return;
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(_) => return,
        }
    }
}

async fn wait_status(client: &RedisClient, up: bool, within: Duration) {
    let deadline = Instant::now() + within;
    while (client.status() == RedisStatus::Up) != up {
        assert!(
            Instant::now() < deadline,
            "status never became {} within {within:?}",
            if up { "Up" } else { "Down" }
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn silent_partition_is_detected_by_health_ping_and_recovers() {
    let base = url::Url::parse(&TestEnv::get().unwrap().redis_url).unwrap();
    let upstream: SocketAddr = format!(
        "{}:{}",
        base.host_str().unwrap(),
        base.port().unwrap_or(6379)
    )
    .parse()
    .unwrap();
    let proxy = BlackholeProxy::start(upstream);
    let mut cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://{}", proxy.addr)),
    });
    cfg.connect_timeout = Duration::from_millis(300);
    cfg.response_timeout = Duration::from_millis(300);
    cfg.health_interval = Duration::from_millis(200);
    let client = RedisClient::connect_lazy(cfg);
    wait_up(&client).await;
    client.ping().await.unwrap();

    proxy.set_blackhole(true);
    // health interval + response timeout + margin
    wait_status(&client, false, Duration::from_millis(200 + 300 + 1500)).await;
    assert_eq!(client.ping().await, Err(RedisError::Down));

    proxy.set_blackhole(false);
    wait_status(&client, true, Duration::from_secs(10)).await;
    client.ping().await.unwrap();
}
