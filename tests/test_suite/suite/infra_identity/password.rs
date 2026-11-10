//! argon2id parameters, verification and rehash detection (plan Task 18, D14).

use argon2::password_hash::{PasswordHash, PasswordHasher as _, SaltString};
use argon2::{Algorithm, Argon2, Params, Version};
use futures_util::future::join_all;
use litellm_domain::identity::password::DUMMY_PHC;
use litellm_infra_identity::Argon2Hasher;
use litellm_ports::identity::{PasswordCheck, PasswordHasher};
use litellm_util::secret::SecretValue;

const CURRENT_PREFIX: &str = "$argon2id$v=19$m=19456,t=2,p=1$";

fn secret(text: &str) -> SecretValue {
    SecretValue::new(text)
}

fn hash_with(m_cost: u32, algorithm: Algorithm, password: &str) -> String {
    let params = Params::new(m_cost, 2, 1, Some(32)).unwrap();
    let salt = SaltString::encode_b64(b"0123456789abcdef").unwrap();
    Argon2::new(algorithm, Version::V0x13, params)
        .hash_password(password.as_bytes(), &salt)
        .unwrap()
        .to_string()
}

#[tokio::test]
async fn argon2id_parameters_and_rehash() {
    let hasher = Argon2Hasher::new();
    let password = secret("correct horse battery staple");

    let first = hasher.hash(&password).await.unwrap();
    let second = hasher.hash(&password).await.unwrap();
    assert!(first.starts_with(CURRENT_PREFIX), "{first}");
    assert_ne!(first, second, "every hash has its own salt");
    let mut fields = first.split('$').skip(4);
    let salt = fields.next().unwrap();
    let output = fields.next().unwrap();
    assert_eq!(salt.len(), 22, "16 salt bytes");
    assert_eq!(output.len(), 43, "32 output bytes");

    assert_eq!(
        hasher.verify(&password, &first).await.unwrap(),
        PasswordCheck::Match {
            needs_rehash: false
        }
    );
    assert_eq!(
        hasher
            .verify(&secret("another password!"), &first)
            .await
            .unwrap(),
        PasswordCheck::Mismatch
    );

    let weaker = hash_with(8192, Algorithm::Argon2id, password.expose());
    assert!(
        weaker.starts_with("$argon2id$v=19$m=8192,t=2,p=1$"),
        "{weaker}"
    );
    assert_eq!(
        hasher.verify(&password, &weaker).await.unwrap(),
        PasswordCheck::Match { needs_rehash: true }
    );
    assert_eq!(
        hasher
            .verify(&secret("another password!"), &weaker)
            .await
            .unwrap(),
        PasswordCheck::Mismatch,
        "a weaker hash still rejects a wrong password"
    );

    let other_algorithm = hash_with(19_456, Algorithm::Argon2i, password.expose());
    assert_eq!(
        hasher.verify(&password, &other_algorithm).await.unwrap(),
        PasswordCheck::Match { needs_rehash: true },
        "only argon2id at the current parameters is up to date"
    );
}

#[tokio::test]
async fn dummy_hash_has_current_parameters_and_never_matches() {
    let hasher = Argon2Hasher::new();
    assert!(DUMMY_PHC.starts_with(CURRENT_PREFIX));
    let real = hasher.hash(&secret("any password at all")).await.unwrap();
    let dummy = PasswordHash::new(DUMMY_PHC).expect("the dummy hash parses");
    let current = PasswordHash::new(&real).unwrap();
    assert_eq!(dummy.algorithm, current.algorithm);
    assert_eq!(dummy.version, current.version);
    let (dummy_params, current_params) = (
        Params::try_from(&dummy).unwrap(),
        Params::try_from(&current).unwrap(),
    );
    assert_eq!(dummy_params.m_cost(), current_params.m_cost());
    assert_eq!(dummy_params.t_cost(), current_params.t_cost());
    assert_eq!(dummy_params.p_cost(), current_params.p_cost());
    assert_eq!(dummy.hash.map(|h| h.len()), current.hash.map(|h| h.len()));
    for attempt in [
        "",
        "password",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    ] {
        assert_eq!(
            hasher.verify(&secret(attempt), DUMMY_PHC).await.unwrap(),
            PasswordCheck::Mismatch,
            "{attempt:?}"
        );
    }
}

#[tokio::test]
async fn unparsable_stored_hash_is_a_mismatch() {
    let hasher = Argon2Hasher::new();
    for stored in [
        "",
        "not-a-phc-string",
        "$argon2id$v=19$m=19456,t=2,p=1$",
        "$2b$12$abc",
    ] {
        assert_eq!(
            hasher
                .verify(&secret("whatever password"), stored)
                .await
                .unwrap(),
            PasswordCheck::Mismatch,
            "{stored:?}"
        );
    }
}

#[tokio::test]
async fn unicode_and_maximum_length_passwords_round_trip() {
    let hasher = Argon2Hasher::new();
    let longest = "x".repeat(128);
    for text in ["pässwörd-пароль-密码", longest.as_str()] {
        let password = secret(text);
        let phc = hasher.hash(&password).await.unwrap();
        assert_eq!(
            hasher.verify(&password, &phc).await.unwrap(),
            PasswordCheck::Match {
                needs_rehash: false
            }
        );
    }
}

#[tokio::test]
async fn many_concurrent_verifications_all_complete() {
    let hasher = Argon2Hasher::new();
    let password = secret("correct horse battery staple");
    let phc = hasher.hash(&password).await.unwrap();
    let runs = (0..24).map(|n| {
        let hasher = hasher.clone();
        let phc = phc.clone();
        let attempt = if n % 2 == 0 {
            password.clone()
        } else {
            secret("wrong password here")
        };
        async move { (n, hasher.verify(&attempt, &phc).await.unwrap()) }
    });
    for (n, outcome) in join_all(runs).await {
        let expected = if n % 2 == 0 {
            PasswordCheck::Match {
                needs_rehash: false,
            }
        } else {
            PasswordCheck::Mismatch
        };
        assert_eq!(outcome, expected, "run {n}");
    }
}
