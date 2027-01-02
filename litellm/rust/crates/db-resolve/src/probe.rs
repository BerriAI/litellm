use std::time::Duration;

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    time::timeout,
};

use crate::tls::{Settled, Settling, SslResponse};

const TIMEOUT: Duration = Duration::from_secs(5);
const SSL_REQUEST: [u8; 8] = [0, 0, 0, 8, 4, 210, 22, 47];
const REFUSED: u8 = b'N';

pub(crate) async fn settle(settling: Settling) -> Settled {
    match settling {
        Settling::Settled(tls) => tls,
        Settling::Ask {
            host,
            port,
            pending,
        } => pending.answer(fetch_host_tls_support(&host, port).await),
    }
}

async fn fetch_host_tls_support(host: &str, port: u16) -> SslResponse {
    match timeout(TIMEOUT, send_ssl_request(host, port))
        .await
        .ok()
        .flatten()
    {
        Some(REFUSED) => SslResponse::Refuses,
        Some(_) => SslResponse::Offers,
        None => SslResponse::Silent,
    }
}

async fn send_ssl_request(host: &str, port: u16) -> Option<u8> {
    let mut stream = TcpStream::connect((host, port)).await.ok()?;
    stream.write_all(&SSL_REQUEST).await.ok()?;
    stream.read_u8().await.ok()
}
