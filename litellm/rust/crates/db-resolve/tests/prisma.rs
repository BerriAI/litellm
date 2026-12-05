use std::path::PathBuf;

use litellm_db::SslMode;
use litellm_db_resolve::{
    Error, Limits, Overlay, Rule, WRITER_URL, interpret,
    prisma::{PrismaUrl, RootCert},
};
use proptest::prelude::*;
use rstest::rstest;

fn database_url(password: &str, location: &str) -> String {
    ["postgresql://", "app", ":", password, "@", location].concat()
}

// nothing listens on this port, and a server that cannot be reached counts as offering TLS
fn server() -> String {
    database_url("secret", "127.0.0.1:1/proxy")
}

fn overlay() -> Overlay {
    Overlay {
        limits: Limits {
            max_connections: Rule::OverUrl(2),
            acquire_timeout: Rule::UnderUrl(None),
            idle_timeout: Rule::UnderUrl(None),
            socket_timeout: Rule::UnderUrl(None),
        },
        unnamed_statements: false,
        session_timeouts: Vec::new(),
        client_identity: None,
    }
}

async fn asked_of_the_server(query: &str) -> (SslMode, Option<PathBuf>) {
    let url = format!("{}?{query}", server());
    let (endpoint, _) = interpret(WRITER_URL, &url, &overlay()).await.unwrap();
    (endpoint.ssl_mode, endpoint.ssl_root_cert)
}

fn for_prisma(query: &str) -> String {
    let server = server();
    let url = format!("{server}?{query}");
    match PrismaUrl::read(WRITER_URL, &url).unwrap() {
        Some(prisma) => prisma.render(None)[server.len() + 1..].to_owned(),
        None => query.to_owned(),
    }
}

#[rstest]
#[case::verify_full(
    "sslmode=verify-full",
    "sslmode=require&sslaccept=strict",
    SslMode::VerifyFull,
    SslMode::VerifyFull,
    None
)]
#[case::verify_full_with_a_root(
    "sslmode=verify-full&sslrootcert=/ca.pem",
    "sslmode=require&sslcert=%2Fca.pem&sslaccept=strict",
    SslMode::VerifyFull,
    SslMode::VerifyFull,
    Some("/ca.pem")
)]
#[case::verify_ca_is_also_checked_by_name_since_prisma_has_no_chain_only_mode(
    "sslmode=verify-ca",
    "sslmode=require&sslaccept=strict",
    SslMode::VerifyCa,
    SslMode::VerifyFull,
    None
)]
#[case::verify_ca_with_a_root(
    "sslmode=verify-ca&sslrootcert=/ca.pem",
    "sslmode=require&sslcert=%2Fca.pem&sslaccept=strict",
    SslMode::VerifyCa,
    SslMode::VerifyFull,
    Some("/ca.pem")
)]
#[case::require_with_a_root_checks_chain_and_name_which_is_stricter_than_libpq(
    "sslmode=require&sslrootcert=/ca.pem",
    "sslmode=require&sslcert=%2Fca.pem&sslaccept=strict",
    SslMode::VerifyFull,
    SslMode::VerifyFull,
    Some("/ca.pem")
)]
#[case::a_root_under_the_default_mode(
    "sslrootcert=/ca.pem",
    "sslcert=%2Fca.pem&sslaccept=strict",
    SslMode::VerifyFull,
    SslMode::VerifyFull,
    Some("/ca.pem")
)]
#[case::a_root_under_prefer(
    "sslmode=prefer&sslrootcert=/ca.pem",
    "sslmode=prefer&sslcert=%2Fca.pem&sslaccept=strict",
    SslMode::VerifyFull,
    SslMode::VerifyFull,
    Some("/ca.pem")
)]
#[case::a_root_under_disable(
    "sslmode=disable&sslrootcert=/ca.pem",
    "sslmode=disable&sslcert=%2Fca.pem&sslaccept=strict",
    SslMode::Disable,
    SslMode::Disable,
    None
)]
#[case::a_strict_the_operator_already_wrote_is_not_repeated(
    "sslmode=verify-full&sslaccept=strict",
    "sslmode=require&sslaccept=strict",
    SslMode::VerifyFull,
    SslMode::VerifyFull,
    None
)]
#[case::an_sslaccept_the_operator_pinned_wins(
    "sslmode=verify-full&sslrootcert=/ca.pem&sslaccept=accept_invalid_certs",
    "sslmode=require&sslaccept=accept_invalid_certs&sslcert=%2Fca.pem",
    SslMode::Require,
    SslMode::Require,
    None
)]
#[case::an_sslcert_the_operator_pinned_wins(
    "sslmode=verify-full&sslrootcert=/ignored.pem&sslcert=/pinned.pem",
    "sslmode=require&sslcert=/pinned.pem&sslaccept=strict",
    SslMode::VerifyFull,
    SslMode::VerifyFull,
    Some("/pinned.pem")
)]
#[tokio::test]
async fn both_spellings_ask_the_same_of_the_server(
    #[case] libpq: &str,
    #[case] prisma: &str,
    #[case] libpq_asks: SslMode,
    #[case] prisma_asks: SslMode,
    #[case] root_cert: Option<&str>,
) {
    let root_cert = root_cert.map(PathBuf::from);

    assert_eq!(for_prisma(libpq), prisma);
    assert_eq!(
        asked_of_the_server(libpq).await,
        (libpq_asks, root_cert.clone())
    );
    assert_eq!(asked_of_the_server(prisma).await, (prisma_asks, root_cert));
}

#[rstest]
#[case::no_query("db.internal/proxy")]
#[case::pool_params_only("db.internal/proxy?connection_limit=5&schema=tenant")]
#[case::require("db.internal/proxy?sslmode=require")]
#[case::disable("db.internal/proxy?sslmode=disable")]
#[case::prisma_strict("db.internal/proxy?sslmode=require&sslaccept=strict&sslcert=/ca.pem")]
#[case::unreadable_with_no_libpq_tls("db.internal:not-a-port/proxy?sslmode=require")]
fn a_url_prisma_reads_as_written_is_handed_over_untouched(#[case] location: &str) {
    let url = database_url("secret", location);

    assert_eq!(PrismaUrl::read(WRITER_URL, &url).unwrap(), None);
}

#[rstest]
#[case::verify_mode("sslmode=verify-full")]
#[case::root_cert("sslrootcert=/ca.pem")]
fn an_unreadable_url_that_asks_for_verification_is_refused_by_its_setting(#[case] query: &str) {
    let url = database_url("secret", &format!("db.internal:not-a-port/proxy?{query}"));

    let refused = PrismaUrl::read("DIRECT_URL", &url).unwrap_err();

    assert!(
        matches!(
            refused,
            Error::Url {
                setting: "DIRECT_URL"
            }
        ),
        "{refused:?}"
    );
}

#[test]
fn everything_but_the_tls_params_survives_byte_for_byte() {
    let url = database_url(
        "s%40cret",
        "db.internal:6432/proxy?connection_limit=5&sslmode=verify-full\
         &options=-c%20lock_timeout%3D5s&sslrootcert=/ca.pem&application_name=a~b#writer",
    );

    let prisma = PrismaUrl::read(WRITER_URL, &url).unwrap().unwrap();

    assert_eq!(
        prisma.render(None),
        database_url(
            "s%40cret",
            "db.internal:6432/proxy?connection_limit=5&sslmode=require\
             &options=-c%20lock_timeout%3D5s&application_name=a~b&sslcert=%2Fca.pem&sslaccept=strict#writer",
        )
    );
}

#[rstest]
#[case::named_port(
    "DB.internal:6432/proxy?sslrootcert=/certs/bundle.pem",
    Some(("/certs/bundle.pem", "db.internal", 6432))
)]
#[case::default_port(
    "db.internal/proxy?sslmode=verify-ca&sslrootcert=/certs/bundle.pem",
    Some(("/certs/bundle.pem", "db.internal", 5432))
)]
#[case::an_sslcert_the_operator_pinned(
    "db.internal/proxy?sslmode=verify-full&sslrootcert=/ignored.pem&sslcert=/pinned.pem",
    None
)]
#[case::no_root("db.internal/proxy?sslmode=verify-full", None)]
fn the_host_is_told_which_root_cert_verifies_which_server(
    #[case] location: &str,
    #[case] root_cert: Option<(&str, &str, u16)>,
) {
    let url = database_url("secret", location);

    let prisma = PrismaUrl::read(WRITER_URL, &url).unwrap().unwrap();

    assert_eq!(
        prisma.root_cert().cloned(),
        root_cert.map(|(path, host, port)| RootCert {
            path: path.to_owned(),
            host: host.to_owned(),
            port,
        })
    );
}

#[rstest]
#[case::a_root_the_host_pinned(
    "sslmode=verify-full&sslrootcert=/certs/bundle.pem",
    "sslmode=require&sslcert=%2Ftmp%2Fone+root.pem&sslaccept=strict"
)]
#[case::an_sslcert_the_operator_pinned_is_not_replaced(
    "sslmode=verify-full&sslrootcert=/ignored.pem&sslcert=/pinned.pem",
    "sslmode=require&sslcert=/pinned.pem&sslaccept=strict"
)]
fn a_root_cert_the_host_pinned_takes_the_place_of_the_one_the_url_names(
    #[case] libpq: &str,
    #[case] prisma: &str,
) {
    let server = server();
    let url = format!("{server}?{libpq}");

    let rendered = PrismaUrl::read(WRITER_URL, &url)
        .unwrap()
        .unwrap()
        .render(Some("/tmp/one root.pem"));

    assert_eq!(rendered, format!("{server}?{prisma}"));
}

fn tls_queries() -> impl Strategy<Value = String> {
    let sslmode = prop::option::of(prop::sample::select(vec![
        "disable",
        "prefer",
        "require",
        "verify-ca",
        "verify-full",
        "allow",
    ]));
    let sslaccept = prop::option::of(prop::sample::select(vec!["strict", "accept_invalid_certs"]));
    let rest = prop::sample::subsequence(
        vec![
            "connection_limit=5",
            "schema=tenant",
            "options=-c%20lock_timeout%3D5s",
            "application_name=a~b",
        ],
        0..=4,
    );
    (sslmode, any::<bool>(), any::<bool>(), sslaccept, rest)
        .prop_flat_map(|(sslmode, sslrootcert, sslcert, sslaccept, rest)| {
            let pairs: Vec<String> = [
                sslmode.map(|mode| format!("sslmode={mode}")),
                sslrootcert.then(|| "sslrootcert=/certs/root.pem".to_owned()),
                sslcert.then(|| "sslcert=/certs/pinned.pem".to_owned()),
                sslaccept.map(|accept| format!("sslaccept={accept}")),
            ]
            .into_iter()
            .flatten()
            .chain(rest.into_iter().map(str::to_owned))
            .collect();
            Just(pairs).prop_shuffle()
        })
        .prop_map(|pairs| pairs.join("&"))
}

proptest! {
    #[test]
    fn respelling_for_prisma_changes_what_is_asked_only_where_prisma_cannot_say_it(query in tls_queries()) {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let (asked, root_cert) = runtime.block_on(asked_of_the_server(&query));
        let sayable = match asked {
            SslMode::VerifyCa => SslMode::VerifyFull,
            other => other,
        };

        let respelled = for_prisma(&query);

        prop_assert_eq!(runtime.block_on(asked_of_the_server(&respelled)), (sayable, root_cert));
        prop_assert_eq!(for_prisma(&respelled), respelled.clone());
        let survivors = |text: &str| -> Vec<String> {
            text.split('&').filter(|pair| !pair.starts_with("ssl")).map(str::to_owned).collect()
        };
        prop_assert_eq!(survivors(&respelled), survivors(&query));
    }
}
