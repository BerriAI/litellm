//! A real local SMTP receiver (plan D11). It speaks enough of the protocol for a client to submit
//! mail over TLS, records the envelope, the message and the credentials it was shown, and can be
//! told to answer a stage with a 4xx or 5xx line or to drop the connection. It imitates no mail
//! provider and keeps the test's own certificate authority, so no client has to skip verification.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::TlsAcceptor;

use crate::SupportError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsKind {
    Starttls,
    Implicit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Auth,
    MailFrom,
    RcptTo,
    Data,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    Reply(Stage, String),
    /// Answers like `Reply` once the stage has been seen the given number of times.
    ReplyAfter(Stage, usize, String),
    Disconnect(Stage),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Received {
    pub from: String,
    pub to: Vec<String>,
    pub data: String,
}

#[derive(Default)]
struct Inner {
    messages: Vec<Received>,
    credentials: Vec<(String, String)>,
    plaintext_commands: Vec<String>,
    fault: Option<Fault>,
    seen: usize,
}

pub struct FakeSmtp {
    addr: SocketAddr,
    ca_pem: String,
    inner: Arc<Mutex<Inner>>,
    task: tokio::task::JoinHandle<()>,
}

struct Server {
    acceptor: TlsAcceptor,
    kind: TlsKind,
    inner: Arc<Mutex<Inner>>,
}

fn lock(inner: &Mutex<Inner>) -> std::sync::MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(PoisonError::into_inner)
}

impl FakeSmtp {
    pub async fn start(kind: TlsKind) -> Result<FakeSmtp, SupportError> {
        let issued = rcgen::generate_simple_self_signed(vec!["localhost".to_owned()])
            .map_err(|error| SupportError::Fixture(error.to_string()))?;
        let key =
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(issued.signing_key.serialize_der()));
        let config =
            ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions()
                .map_err(|error| SupportError::Fixture(error.to_string()))?
                .with_no_client_auth()
                .with_single_cert(vec![CertificateDer::from(issued.cert.der().to_vec())], key)
                .map_err(|error| SupportError::Fixture(error.to_string()))?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let inner = Arc::new(Mutex::new(Inner::default()));
        let server = Arc::new(Server {
            acceptor: TlsAcceptor::from(Arc::new(config)),
            kind,
            inner: Arc::clone(&inner),
        });
        let task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let server = Arc::clone(&server);
                tokio::spawn(async move { server.serve(stream).await });
            }
        });
        Ok(FakeSmtp {
            addr,
            ca_pem: issued.cert.pem(),
            inner,
            task,
        })
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn ca_pem(&self) -> &str {
        &self.ca_pem
    }

    pub fn set_fault(&self, fault: Option<Fault>) {
        lock(&self.inner).fault = fault;
    }

    pub fn messages(&self) -> Vec<Received> {
        lock(&self.inner).messages.clone()
    }

    pub fn credentials(&self) -> Vec<(String, String)> {
        lock(&self.inner).credentials.clone()
    }

    /// Commands a client sent before TLS was in place, other than the greeting and `STARTTLS`.
    pub fn plaintext_commands(&self) -> Vec<String> {
        lock(&self.inner).plaintext_commands.clone()
    }
}

impl Drop for FakeSmtp {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn reply<W: AsyncWrite + Unpin>(out: &mut W, text: &str) -> bool {
    out.write_all(format!("{text}\r\n").as_bytes())
        .await
        .is_ok()
        && out.flush().await.is_ok()
}

async fn line<R: AsyncBufReadExt + Unpin>(input: &mut R) -> Option<String> {
    let mut text = String::new();
    match input.read_line(&mut text).await {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(text.trim_end().to_owned()),
    }
}

fn address(argument: &str) -> String {
    argument
        .split_once(':')
        .map(|(_, rest)| rest.trim())
        .unwrap_or_default()
        .trim_matches(|c| c == '<' || c == '>')
        .to_owned()
}

fn decode(text: &str) -> String {
    STANDARD
        .decode(text.trim())
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_default()
}

impl Server {
    async fn serve(&self, stream: TcpStream) {
        match self.kind {
            TlsKind::Implicit => {
                let Ok(tls) = self.acceptor.accept(stream).await else {
                    return;
                };
                self.secure(tls, true).await;
            }
            TlsKind::Starttls => self.plain(stream).await,
        }
    }

    async fn plain(&self, stream: TcpStream) {
        let mut stream = BufReader::new(stream);
        if !reply(&mut stream, "220 fake-smtp ready").await {
            return;
        }
        while let Some(text) = line(&mut stream).await {
            let verb = text
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_uppercase();
            let ok = match verb.as_str() {
                "EHLO" | "HELO" => reply(&mut stream, "250-fake-smtp\r\n250 STARTTLS").await,
                "STARTTLS" => {
                    if !reply(&mut stream, "220 go ahead").await {
                        return;
                    }
                    if let Ok(tls) = self.acceptor.accept(stream.into_inner()).await {
                        self.secure(tls, false).await;
                    }
                    return;
                }
                "QUIT" => {
                    reply(&mut stream, "221 bye").await;
                    return;
                }
                _ => {
                    lock(&self.inner).plaintext_commands.push(text);
                    reply(&mut stream, "530 must issue a STARTTLS command first").await
                }
            };
            if !ok {
                return;
            }
        }
    }

    fn fault_at(&self, stage: Stage) -> Option<Fault> {
        let mut inner = lock(&self.inner);
        match inner.fault.clone()? {
            Fault::Reply(at, text) if at == stage => Some(Fault::Reply(at, text)),
            Fault::Disconnect(at) if at == stage => Some(Fault::Disconnect(at)),
            Fault::ReplyAfter(at, after, text) if at == stage => {
                inner.seen += 1;
                (inner.seen > after).then_some(Fault::Reply(at, text))
            }
            _ => None,
        }
    }

    async fn secure<S: AsyncRead + AsyncWrite + Unpin>(&self, stream: S, greet: bool) {
        let mut stream = BufReader::new(stream);
        if greet && !reply(&mut stream, "220 fake-smtp ready").await {
            return;
        }
        let mut from = String::new();
        let mut to: Vec<String> = Vec::new();
        while let Some(text) = line(&mut stream).await {
            let (verb, argument) = text.split_once(' ').unwrap_or((text.as_str(), ""));
            let stage = match verb.to_uppercase().as_str() {
                "AUTH" => Some(Stage::Auth),
                "MAIL" => Some(Stage::MailFrom),
                "RCPT" => Some(Stage::RcptTo),
                "DATA" => Some(Stage::Data),
                _ => None,
            };
            if let Some(fault) = stage.and_then(|stage| self.fault_at(stage)) {
                match fault {
                    Fault::Disconnect(_) => return,
                    Fault::Reply(_, answer) | Fault::ReplyAfter(_, _, answer) => {
                        if !reply(&mut stream, &answer).await {
                            return;
                        }
                        continue;
                    }
                }
            }
            let ok = match verb.to_uppercase().as_str() {
                "EHLO" | "HELO" => {
                    reply(&mut stream, "250-fake-smtp\r\n250 AUTH PLAIN LOGIN").await
                }
                "AUTH" => self.auth(&mut stream, argument).await,
                "MAIL" => {
                    from = address(argument);
                    to.clear();
                    reply(&mut stream, "250 ok").await
                }
                "RCPT" => {
                    to.push(address(argument));
                    reply(&mut stream, "250 ok").await
                }
                "DATA" => self.data(&mut stream, &from, &to).await,
                "RSET" | "NOOP" => reply(&mut stream, "250 ok").await,
                "QUIT" => {
                    reply(&mut stream, "221 bye").await;
                    return;
                }
                _ => reply(&mut stream, "502 not implemented").await,
            };
            if !ok {
                return;
            }
        }
    }

    async fn auth<S: AsyncRead + AsyncWrite + Unpin>(
        &self,
        stream: &mut BufReader<S>,
        argument: &str,
    ) -> bool {
        let (mechanism, initial) = argument.split_once(' ').unwrap_or((argument, ""));
        let credentials = match mechanism.to_uppercase().as_str() {
            "PLAIN" => {
                let response = if initial.is_empty() {
                    if !reply(stream, "334 ").await {
                        return false;
                    }
                    let Some(text) = line(stream).await else {
                        return false;
                    };
                    text
                } else {
                    initial.to_owned()
                };
                let decoded = decode(&response);
                let mut parts = decoded.split('\0');
                let _authzid = parts.next();
                (
                    parts.next().unwrap_or_default().to_owned(),
                    parts.next().unwrap_or_default().to_owned(),
                )
            }
            "LOGIN" => {
                if !reply(stream, "334 VXNlcm5hbWU6").await {
                    return false;
                }
                let Some(user) = line(stream).await else {
                    return false;
                };
                if !reply(stream, "334 UGFzc3dvcmQ6").await {
                    return false;
                }
                let Some(password) = line(stream).await else {
                    return false;
                };
                (decode(&user), decode(&password))
            }
            _ => return reply(stream, "504 mechanism not supported").await,
        };
        lock(&self.inner).credentials.push(credentials);
        reply(stream, "235 authenticated").await
    }

    async fn data<S: AsyncRead + AsyncWrite + Unpin>(
        &self,
        stream: &mut BufReader<S>,
        from: &str,
        to: &[String],
    ) -> bool {
        if !reply(stream, "354 end with <CRLF>.<CRLF>").await {
            return false;
        }
        let mut data = String::new();
        loop {
            let Some(text) = line(stream).await else {
                return false;
            };
            if text == "." {
                break;
            }
            data.push_str(
                text.strip_prefix('.')
                    .filter(|_| text.starts_with(".."))
                    .unwrap_or(&text),
            );
            data.push_str("\r\n");
        }
        lock(&self.inner).messages.push(Received {
            from: from.to_owned(),
            to: to.to_vec(),
            data,
        });
        reply(stream, "250 queued").await
    }
}
