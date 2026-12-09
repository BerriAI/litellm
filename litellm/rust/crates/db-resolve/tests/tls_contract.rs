//! Each URL crosses the same resolver and writer boundaries that the database clients use.

use std::path::PathBuf;

use litellm_db::SslMode;
use litellm_db_resolve::{DatabaseUrl, Overlay, WRITER_URL, interpret, libpq, pgbouncer, quaint};
use rstest::rstest;
use serde::Deserialize;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    query: String,
    offered: Option<bool>,
    mode: Option<SslMode>,
    root: Option<PathBuf>,
    prisma: Option<String>,
    prisma_mode: Option<SslMode>,
    libpq: String,
    pgbouncer: Option<String>,
}

async fn pool(url: &str) -> Option<(SslMode, Option<PathBuf>)> {
    interpret(WRITER_URL, url, &Overlay::python(1, None))
        .await
        .ok()
        .map(|(pool, _)| (pool.ssl_mode, pool.ssl_root_cert))
}

#[rstest]
#[tokio::test]
async fn every_tls_contract_case_survives_all_representable_round_trips() {
    let cases: Vec<Case> = serde_yaml_ng::from_str(include_str!("fixtures/tls.yaml")).unwrap();
    for case in cases {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("postgresql://user@{}/db?", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut request = [0; 8];
                stream.read_exact(&mut request).await.unwrap();
                assert_eq!(request, [0, 0, 0, 8, 4, 210, 22, 47]);
                stream
                    .write_all(if case.offered.expect("unexpected probe") {
                        b"S"
                    } else {
                        b"N"
                    })
                    .await
                    .unwrap();
            }
        });
        let url = format!("{base}{}", case.query);
        let parsed = DatabaseUrl::parse(WRITER_URL, &url);
        let expected = case.mode.map(|mode| (mode, case.root.clone()));
        assert_eq!(pool(&url).await, expected, "{}", case.name);

        let libpq = libpq::connect_options(&url)
            .unwrap()
            .settle()
            .await
            .to_string();
        assert_eq!(libpq, format!("{base}{}", case.libpq), "{}", case.name);
        assert_eq!(pool(&libpq).await, expected, "{}", case.name);

        let prisma = quaint::connect_options(&parsed)
            .ok()
            .map(|options| match options {
                None => url.clone(),
                Some(options) => {
                    let ca = options.root_cert.as_ref().map(|ca| ca.path.clone());
                    options.pin(ca).to_string()
                }
            });
        assert_eq!(
            prisma,
            case.prisma.map(|query| format!("{base}{query}")),
            "{}",
            case.name
        );
        if let Some(prisma) = prisma {
            let mode = case.prisma_mode.or(case.mode);
            assert_eq!(
                pool(&prisma).await,
                mode.map(|m| (m, case.root.clone())),
                "{}",
                case.name
            );
        }

        let ini = pgbouncer::upstream(&parsed, &Overlay::python(1, None))
            .await
            .ok()
            .map(|opts| opts.tls.to_string());
        let expected_ini = case.pgbouncer.map(|mode| {
            let root = case
                .root
                .map(|path| format!("\nserver_tls_ca_file = {}", path.display()))
                .unwrap_or_default();
            format!("server_tls_sslmode = {mode}{root}")
        });
        assert_eq!(ini, expected_ini, "{}", case.name);
        server.abort();
        if let Err(error) = server.await {
            assert!(error.is_cancelled(), "{error}");
        }
    }
}
