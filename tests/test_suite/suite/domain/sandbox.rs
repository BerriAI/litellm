use std::time::Duration;

use hmac::{Hmac, Mac};
use litellm_domain::ids::UserId;
use litellm_domain::mcp::stdio::Isolation;
use litellm_domain::sandbox::instance::{InstanceEvent, InstanceState, transition};
use litellm_domain::sandbox::quota::{Counts, QuotaExceeded, QuotaLevel, Quotas, admit};
use litellm_domain::sandbox::spec::{IsolationError, env_fingerprint, isolation_key};
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};
use ulid::Ulid;

const KEY: [u8; 32] = [5; 32];

fn env(pairs: &[(&str, &str)]) -> Vec<(String, SecretValue)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), SecretValue::new(*v)))
        .collect()
}

#[test]
fn env_fingerprint_is_hmac_and_changes_with_any_value() {
    let base = env(&[("A", "1"), ("B", "2")]);
    let fp = env_fingerprint(&base, &KEY);

    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&KEY).unwrap();
    mac.update(b"litellm-sandbox-env-v1|");
    mac.update(&2u64.to_be_bytes());
    for (name, value) in [("A", "1"), ("B", "2")] {
        mac.update(&(name.len() as u64).to_be_bytes());
        mac.update(name.as_bytes());
        mac.update(&(value.len() as u64).to_be_bytes());
        mac.update(value.as_bytes());
    }
    assert_eq!(fp.as_slice(), mac.finalize().into_bytes().as_slice());

    let mut plain = Sha256::new();
    plain.update(b"A=1B=2");
    assert_ne!(
        fp.as_slice(),
        plain.finalize().as_slice(),
        "not an unkeyed hash of the plaintext"
    );

    assert_eq!(
        fp,
        env_fingerprint(&env(&[("B", "2"), ("A", "1")]), &KEY),
        "order does not matter"
    );
    assert_ne!(
        fp,
        env_fingerprint(&env(&[("A", "1"), ("B", "3")]), &KEY),
        "a changed value"
    );
    assert_ne!(
        fp,
        env_fingerprint(&env(&[("A", "1"), ("C", "2")]), &KEY),
        "a changed name"
    );
    assert_ne!(
        fp,
        env_fingerprint(&env(&[("A", "1")]), &KEY),
        "a removed entry"
    );
    assert_ne!(
        fp,
        env_fingerprint(&env(&[("A", "1"), ("B", "2"), ("C", "")]), &KEY),
        "an added entry"
    );
    assert_ne!(fp, env_fingerprint(&base, &[6; 32]), "another key");
    assert_ne!(
        env_fingerprint(&env(&[("A", "bc")]), &KEY),
        env_fingerprint(&env(&[("Ab", "c")]), &KEY),
        "name and value boundaries are length-prefixed"
    );
    assert_ne!(
        env_fingerprint(&[], &KEY),
        env_fingerprint(&env(&[("", "")]), &KEY)
    );
}

#[test]
fn isolation_key_per_user_per_session_shared_shapes() {
    let alice = UserId::new(Ulid::from_parts(1_793_491_200_000, 1));
    let bob = UserId::new(Ulid::from_parts(1_793_491_200_000, 2));

    let a = isolation_key(Isolation::PerUser, Some(alice), Some("sess")).unwrap();
    assert_eq!(a, format!("user:{alice}"));
    assert_ne!(
        a,
        isolation_key(Isolation::PerUser, Some(bob), None).unwrap()
    );
    assert_eq!(
        isolation_key(Isolation::PerUser, None, Some("sess")),
        Err(IsolationError::MissingUser)
    );

    assert_eq!(
        isolation_key(Isolation::PerSession, Some(alice), Some("sess-1")).unwrap(),
        "session:sess-1"
    );
    assert_ne!(
        isolation_key(Isolation::PerSession, None, Some("sess-1")).unwrap(),
        isolation_key(Isolation::PerSession, None, Some("sess-2")).unwrap()
    );
    for bad in [None, Some(""), Some("has space"), Some("new\nline")] {
        assert_eq!(
            isolation_key(Isolation::PerSession, Some(alice), bad),
            Err(IsolationError::MissingSession),
            "{bad:?}"
        );
    }

    assert_eq!(
        isolation_key(Isolation::Shared, Some(alice), Some("s")).unwrap(),
        "shared"
    );
    assert_eq!(
        isolation_key(Isolation::Shared, None, None).unwrap(),
        "shared"
    );
}

fn quotas() -> Quotas {
    Quotas {
        per_org: 10,
        per_user: 3,
        platform: 100,
        retry_after: Duration::from_secs(7),
    }
}

#[test]
fn quota_denies_with_retry_after_at_each_level() {
    let ok = Counts {
        org: 9,
        user: 2,
        platform: 99,
    };
    assert_eq!(admit(&quotas(), &ok), Ok(()));

    let denied = |level| {
        Err(QuotaExceeded {
            level,
            retry_after: Duration::from_secs(7),
        })
    };
    assert_eq!(
        admit(&quotas(), &Counts { user: 3, ..ok }),
        denied(QuotaLevel::User)
    );
    assert_eq!(
        admit(&quotas(), &Counts { org: 10, ..ok }),
        denied(QuotaLevel::Org)
    );
    assert_eq!(
        admit(
            &quotas(),
            &Counts {
                platform: 100,
                ..ok
            }
        ),
        denied(QuotaLevel::Platform)
    );
    assert_eq!(
        admit(&quotas(), &Counts { user: 50, ..ok }),
        denied(QuotaLevel::User)
    );
    assert_eq!(
        admit(
            &quotas(),
            &Counts {
                org: 10,
                user: 3,
                platform: 100
            }
        ),
        denied(QuotaLevel::Platform),
        "the broadest saturated level is reported"
    );
    assert_eq!(
        admit(
            &quotas(),
            &Counts {
                org: 10,
                user: 3,
                platform: 5
            }
        ),
        denied(QuotaLevel::Org)
    );
    assert!(
        admit(
            &Quotas {
                per_user: 0,
                ..quotas()
            },
            &Counts {
                org: 0,
                user: 0,
                platform: 0
            }
        )
        .is_err()
    );
}

#[test]
fn instance_state_machine_has_no_resurrection_from_gone() {
    use InstanceEvent as E;
    use InstanceState as S;
    let all_states = [S::Starting, S::Running, S::Failed, S::Recycling, S::Gone];
    let all_events = [E::Started, E::StartFailed, E::Exited, E::Recycle, E::Reaped];

    let allowed = [
        (S::Starting, E::Started, S::Running),
        (S::Starting, E::StartFailed, S::Failed),
        (S::Starting, E::Exited, S::Failed),
        (S::Running, E::Exited, S::Failed),
        (S::Starting, E::Recycle, S::Recycling),
        (S::Running, E::Recycle, S::Recycling),
        (S::Failed, E::Recycle, S::Recycling),
        (S::Recycling, E::Reaped, S::Gone),
        (S::Failed, E::Reaped, S::Gone),
    ];
    for from in all_states {
        for event in all_events {
            let want = allowed.iter().find(|(f, e, _)| *f == from && *e == event);
            match (transition(from, event), want) {
                (Ok(got), Some((_, _, expected))) => {
                    assert_eq!(got, *expected, "{from:?} {event:?}")
                }
                (Err(e), None) => {
                    assert_eq!(e.from, from.name());
                    assert_eq!(e.event, event.name());
                }
                (got, want) => panic!("{from:?} + {event:?}: got {got:?}, want {want:?}"),
            }
        }
    }
    for event in all_events {
        assert!(
            transition(S::Gone, event).is_err(),
            "Gone never moves: {event:?}"
        );
    }
}

mod egress {
    use std::net::IpAddr;

    use litellm_domain::mcp::stdio::EgressTarget;
    use litellm_domain::net::{is_internal_ip, is_never_reachable};
    use litellm_domain::sandbox::egress::{EgressPolicy, ip_always_denied};

    fn target(host: &str, port: u16) -> EgressTarget {
        EgressTarget {
            host: host.to_owned(),
            port,
        }
    }

    #[test]
    fn egress_denylist_matches_url_policy_internal_and_metadata_set() {
        for raw in [
            "169.254.169.254",
            "127.0.0.1",
            "10.1.2.3",
            "192.168.0.9",
            "100.100.100.200",
            "100.64.0.1",
            "::1",
            "fd00:ec2::254",
            "::ffff:10.0.0.1",
            "fe80::1",
        ] {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(
                ip_always_denied(ip),
                "{raw} must be denied for sandbox egress"
            );
            assert!(is_internal_ip(ip) || is_never_reachable(ip));
        }
        for raw in ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"] {
            assert!(!ip_always_denied(raw.parse().unwrap()), "{raw} is public");
        }
    }

    #[test]
    fn egress_policy_is_default_deny_exact_host_and_port_and_drops_denied_addresses() {
        let policy = EgressPolicy::new(
            &[
                target("example.com", 443),
                target("169.254.169.254", 80),
                target("10.0.0.5", 443),
            ],
            &[target("mirror.internal.example", 8443)],
        );
        assert!(policy.allows("example.com", 443));
        assert!(policy.allows("EXAMPLE.com.", 443));
        assert!(policy.allows("mirror.internal.example", 8443));
        assert!(!policy.allows("example.com", 80));
        assert!(!policy.allows("example.com.evil.test", 443));
        assert!(!policy.allows("169.254.169.254", 80));
        assert!(!policy.allows("10.0.0.5", 443));
        assert!(!policy.allows("93.184.216.34", 443));
        assert!(EgressPolicy::new(&[], &[]).is_empty());
        assert!(!EgressPolicy::new(&[], &[]).allows("example.com", 443));
    }
}
