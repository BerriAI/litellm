use std::{collections::BTreeMap, path::Path, sync::Arc};

use litellm_config::Config;
use litellm_db::ConnectOptions;
use litellm_db_resolve::{
    Error, IdentityProblem, Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, Rule, WRITER_URL,
    interpret, resolve,
};
use litellm_secrets::{OidcResolver, SecretManagerState, SecretResolver};
use p12_keystore::{
    Certificate, EncryptionAlgorithm, KeyStore, KeyStoreEntry, PrivateKey, PrivateKeyChain,
};
use rcgen::{CertifiedKey, KeyPair, generate_simple_self_signed};
use rstest::rstest;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
use tempfile::TempDir;
use url::form_urlencoded::byte_serialize;

fn overlay() -> Overlay {
    Overlay {
        limits: Limits {
            max_connections: Rule::OverUrl(2),
            acquire_timeout: Rule::UnderUrl(Some(10.0)),
            connect_timeout: Rule::UnderUrl(Some(PRISMA_CONNECT_TIMEOUT_SECONDS)),
            idle_timeout: Rule::UnderUrl(None),
            socket_timeout: Rule::UnderUrl(None),
        },
        unnamed_statements: false,
        session_timeouts: Vec::new(),
    }
}

fn password() -> String {
    ["pkcs12", "pass", "phrase"].join("-")
}

fn issued(name: &str) -> CertifiedKey<KeyPair> {
    generate_simple_self_signed(vec![name.to_owned()]).unwrap()
}

fn certificate(issued: &CertifiedKey<KeyPair>) -> Certificate {
    Certificate::from_der(issued.cert.der()).unwrap()
}

fn key_chain(owner: &CertifiedKey<KeyPair>, certs: Vec<Certificate>) -> KeyStoreEntry {
    let key = PrivateKey::from_der(&owner.signing_key.serialize_der()).unwrap();
    KeyStoreEntry::PrivateKeyChain(PrivateKeyChain::new("client", key, certs))
}

struct Bundle {
    directory: TempDir,
}

impl Bundle {
    fn write(
        entries: Vec<(&str, KeyStoreEntry)>,
        password: &str,
        algorithm: EncryptionAlgorithm,
    ) -> Self {
        let mut store = KeyStore::new();
        for (alias, entry) in entries {
            store.add_entry(alias, entry);
        }
        let bytes = store
            .writer(password)
            .encryption_algorithm(algorithm)
            .write()
            .unwrap();
        let directory = TempDir::new().unwrap();
        std::fs::write(directory.path().join("client.p12"), bytes).unwrap();
        Self { directory }
    }

    fn path(&self) -> String {
        path_value(&self.directory.path().join("client.p12"))
    }
}

fn path_value(path: &Path) -> String {
    byte_serialize(path.to_str().unwrap().as_bytes()).collect()
}

async fn read(query: &str) -> Result<ConnectOptions, Error> {
    interpret(
        WRITER_URL,
        &format!("postgresql://u@db/proxy?{query}"),
        &overlay(),
    )
    .await
    .map(|(endpoint, _)| endpoint)
}

fn certificate_ders(pem: &str) -> Vec<CertificateDer<'static>> {
    CertificateDer::pem_slice_iter(pem.as_bytes())
        .collect::<Result<_, _>>()
        .unwrap()
}

#[rstest]
#[case::pbes2_aes_256(EncryptionAlgorithm::PbeWithHmacSha256AndAes256)]
#[case::legacy_triple_des(EncryptionAlgorithm::PbeWithShaAnd3KeyTripleDesCbc)]
#[case::legacy_rc2_40(EncryptionAlgorithm::PbeWithShaAnd40BitRc4Cbc)]
#[tokio::test]
async fn the_identity_is_the_keys_certificate_then_the_others_in_file_order(
    #[case] algorithm: EncryptionAlgorithm,
) {
    let client = issued("client");
    let before = issued("before");
    let after = issued("after");
    let bundle = Bundle::write(
        vec![
            ("before", KeyStoreEntry::Certificate(certificate(&before))),
            (
                "client",
                key_chain(&client, vec![certificate(&client), certificate(&after)]),
            ),
        ],
        &password(),
        algorithm,
    );

    let endpoint = read(&format!(
        "sslmode=require&sslidentity={}&sslpassword={}",
        bundle.path(),
        password()
    ))
    .await
    .unwrap();

    let identity = endpoint.ssl_client.unwrap();
    assert_eq!(
        certificate_ders(&identity.cert_pem),
        [client.cert.der(), before.cert.der(), after.cert.der()].map(|der| der.clone())
    );
    assert_eq!(
        PrivateKeyDer::from_pem_slice(identity.key_pem.expose().as_bytes())
            .unwrap()
            .secret_der(),
        client.signing_key.serialize_der()
    );
}

#[tokio::test]
async fn a_bundle_without_a_password_opens_without_sslpassword() {
    let client = issued("client");
    let bundle = Bundle::write(
        vec![("client", key_chain(&client, vec![certificate(&client)]))],
        "",
        EncryptionAlgorithm::PbeWithHmacSha256AndAes256,
    );

    let endpoint = read(&format!("sslidentity={}", bundle.path()))
        .await
        .unwrap();

    assert_eq!(
        certificate_ders(&endpoint.ssl_client.unwrap().cert_pem),
        [client.cert.der().clone()]
    );
}

#[tokio::test]
async fn a_url_with_tls_disabled_reads_no_file() {
    let directory = TempDir::new().unwrap();

    let endpoint = read(&format!(
        "sslmode=disable&sslidentity={}",
        path_value(&directory.path().join("missing.p12"))
    ))
    .await
    .unwrap();

    assert_eq!(endpoint.ssl_client, None);
}

#[derive(Clone, Copy, Debug)]
enum Broken {
    WrongPassword,
    CertificatesOnly,
    KeyWithoutItsCertificate,
    NoFile,
}

#[rstest]
#[case::wrong_password(Broken::WrongPassword)]
#[case::no_private_key(Broken::CertificatesOnly)]
#[case::a_key_without_its_certificate(Broken::KeyWithoutItsCertificate)]
#[case::no_file(Broken::NoFile)]
#[tokio::test]
async fn an_identity_the_pool_cannot_send_is_refused_by_setting_name(#[case] broken: Broken) {
    let client = issued("client");
    let entry = match broken {
        Broken::CertificatesOnly => KeyStoreEntry::Certificate(certificate(&client)),
        Broken::KeyWithoutItsCertificate => key_chain(&client, vec![certificate(&issued("other"))]),
        Broken::WrongPassword | Broken::NoFile => key_chain(&client, vec![certificate(&client)]),
    };
    let bundle = Bundle::write(
        vec![("client", entry)],
        &password(),
        EncryptionAlgorithm::PbeWithHmacSha256AndAes256,
    );
    let path = match broken {
        Broken::NoFile => path_value(&bundle.directory.path().join("missing.p12")),
        _ => bundle.path(),
    };
    let sent_password = match broken {
        Broken::WrongPassword => ["not", "it"].join("-"),
        _ => password(),
    };

    let refused = read(&format!("sslidentity={path}&sslpassword={sent_password}"))
        .await
        .unwrap_err();

    let Error::ClientIdentity { setting, problem } = &refused else {
        panic!("{refused:?}");
    };
    assert_eq!(setting, "DATABASE_URL ?sslidentity");
    assert!(
        match broken {
            Broken::WrongPassword => matches!(problem, IdentityProblem::Pkcs12(_)),
            Broken::CertificatesOnly | Broken::KeyWithoutItsCertificate => {
                matches!(problem, IdentityProblem::Incomplete)
            }
            Broken::NoFile => matches!(problem, IdentityProblem::Read(_)),
        },
        "{problem:?}"
    );
    let message = refused.to_string();
    assert!(!message.contains(&sent_password), "{message}");
    assert!(!message.contains("postgresql://"), "{message}");
}

#[tokio::test]
async fn an_identity_read_for_a_url_that_settles_without_tls_is_not_sent() {
    let client = issued("client");
    let bundle = Bundle::write(
        vec![("client", key_chain(&client, vec![certificate(&client)]))],
        &password(),
        EncryptionAlgorithm::PbeWithHmacSha256AndAes256,
    );

    let endpoint = read(&format!(
        "sslmode=require&libpq_sslmode=disable&sslidentity={}&sslpassword={}",
        bundle.path(),
        password()
    ))
    .await
    .unwrap();

    assert_eq!(endpoint.ssl_client, None);
}

#[tokio::test]
async fn the_gateway_sends_the_identity_its_database_urls_name() {
    let client = issued("client");
    let bundle = Bundle::write(
        vec![("client", key_chain(&client, vec![certificate(&client)]))],
        &password(),
        EncryptionAlgorithm::PbeWithHmacSha256AndAes256,
    );
    let url = format!(
        "postgresql://u@db/proxy?sslmode=require&sslidentity={}&sslpassword={}",
        bundle.path(),
        password()
    );
    let variables = BTreeMap::from([
        ("DATABASE_URL".to_owned(), url.clone()),
        ("DATABASE_URL_READ_REPLICA".to_owned(), url),
    ]);
    let secrets = SecretResolver::new_python_compatible(
        Arc::new(SecretManagerState::default()),
        Arc::new(move |name: &str| variables.get(name).cloned()),
        OidcResolver::new(litellm_http::Client::for_test()),
    );

    let database = resolve(
        &Config::from_yaml("model_list: []")
            .unwrap()
            .general_settings,
        &secrets,
    )
    .await
    .unwrap()
    .unwrap();

    let sent = [Some(database.writer), database.reader]
        .map(|endpoint| certificate_ders(&endpoint.unwrap().ssl_client.unwrap().cert_pem));
    assert_eq!(
        sent,
        [
            vec![client.cert.der().clone()],
            vec![client.cert.der().clone()]
        ]
    );
}
