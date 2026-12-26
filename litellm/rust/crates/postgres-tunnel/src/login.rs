//! Logs in to the database with the stored password, up to the point where it says the login is done.

use std::{io, time::Duration};

use bytes::BytesMut;
use fallible_iterator::FallibleIterator;
use postgres_protocol::{
    authentication::{
        md5_hash,
        sasl::{self, ChannelBinding, ScramSha256},
    },
    message::{
        backend::{ErrorFields, Message},
        frontend,
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    time::timeout,
};

use crate::{Encryption, Error, Login, Target, opening::Start, upstream::Stream};

const LOGIN_WAIT: Duration = Duration::from_secs(15);
const LONGEST_MESSAGE: usize = 64 * 1024;

/// A logged in connection, with the bytes the database already sent for the client.
pub struct LoggedIn {
    pub upstream: Box<dyn Stream>,
    pub first: BytesMut,
}

pub async fn log_in(target: &Target, login: &Login, start: &Start) -> Result<LoggedIn, Error> {
    let upstream = target.connect().await?;
    let encrypted = matches!(target.encryption, Encryption::Verified { .. });
    let conversation = Conversation {
        upstream,
        received: BytesMut::new(),
        for_client: BytesMut::new(),
    };
    timeout(
        LOGIN_WAIT,
        conversation.run(
            login,
            start.message(&login.username, &target.database),
            encrypted,
        ),
    )
    .await
    .map_err(|_| Error::TimedOut)?
}

struct Conversation {
    upstream: Box<dyn Stream>,
    received: BytesMut,
    for_client: BytesMut,
}

impl Conversation {
    async fn run(
        mut self,
        login: &Login,
        start: BytesMut,
        encrypted: bool,
    ) -> Result<LoggedIn, Error> {
        let password = login.password.expose().as_bytes();
        self.send(&start).await?;
        loop {
            match self.message().await? {
                Message::AuthenticationOk => {
                    let mut first = BytesMut::from(&[b'R', 0, 0, 0, 8, 0, 0, 0, 0][..]);
                    first.unsplit(self.for_client);
                    first.unsplit(self.received);
                    return Ok(LoggedIn {
                        upstream: self.upstream,
                        first,
                    });
                }
                Message::AuthenticationCleartextPassword if encrypted => {
                    self.send_password(password).await?;
                }
                Message::AuthenticationMd5Password(asked) if encrypted => {
                    let hash = md5_hash(login.username.as_bytes(), password, asked.salt());
                    self.send_password(hash.as_bytes()).await?;
                }
                Message::AuthenticationSasl(offered) => {
                    let scram = offered
                        .mechanisms()
                        .any(|name| Ok(name == sasl::SCRAM_SHA_256))
                        .map_err(Error::Lost)?;
                    if !scram {
                        return Err(Error::UnsupportedLogin);
                    }
                    self.scram(password).await?;
                }
                Message::ErrorResponse(body) => return Err(refused(body.fields())),
                Message::NoticeResponse(_) => {}
                _ => return Err(Error::UnsupportedLogin),
            }
        }
    }

    async fn scram(&mut self, password: &[u8]) -> Result<(), Error> {
        let mut scram = ScramSha256::new(password, ChannelBinding::unsupported());
        let mut first = BytesMut::new();
        frontend::sasl_initial_response(sasl::SCRAM_SHA_256, scram.message(), &mut first)
            .map_err(Error::Lost)?;
        self.send(&first).await?;
        match self.message().await? {
            Message::AuthenticationSaslContinue(body) => {
                scram.update(body.data()).map_err(Error::Lost)?;
            }
            Message::ErrorResponse(body) => return Err(refused(body.fields())),
            _ => return Err(Error::UnsupportedLogin),
        }
        let mut proof = BytesMut::new();
        frontend::sasl_response(scram.message(), &mut proof).map_err(Error::Lost)?;
        self.send(&proof).await?;
        match self.message().await? {
            Message::AuthenticationSaslFinal(body) => {
                scram.finish(body.data()).map_err(Error::Lost)
            }
            Message::ErrorResponse(body) => Err(refused(body.fields())),
            _ => Err(Error::UnsupportedLogin),
        }
    }

    async fn send_password(&mut self, password: &[u8]) -> Result<(), Error> {
        let mut message = BytesMut::new();
        frontend::password_message(password, &mut message).map_err(Error::Lost)?;
        self.send(&message).await
    }

    async fn send(&mut self, message: &[u8]) -> Result<(), Error> {
        self.upstream
            .write_all(message)
            .await
            .map_err(Error::Lost)?;
        self.upstream.flush().await.map_err(Error::Lost)
    }

    /// The next message about the login. One that settles the protocol version is the client's to read.
    async fn message(&mut self) -> Result<Message, Error> {
        loop {
            if let Some(length) = whole_message(&self.received)? {
                if self.received[0] == b'v' {
                    self.for_client.unsplit(self.received.split_to(length));
                    continue;
                }
                return Message::parse(&mut self.received)
                    .map_err(Error::Lost)?
                    .ok_or(Error::UnsupportedLogin);
            }
            let read = self.upstream.read_buf(&mut self.received).await;
            if read.map_err(Error::Lost)? == 0 {
                return Err(Error::Lost(io::ErrorKind::UnexpectedEof.into()));
            }
        }
    }
}

/// The length of the first message, once all of it is here.
fn whole_message(received: &[u8]) -> Result<Option<usize>, Error> {
    let [_, a, b, c, d, ..] = *received else {
        return Ok(None);
    };
    let length = u32::from_be_bytes([a, b, c, d]) as usize + 1;
    if length > LONGEST_MESSAGE {
        return Err(Error::Lost(io::ErrorKind::InvalidData.into()));
    }
    Ok((received.len() >= length).then_some(length))
}

/// Keeps the five characters that say what went wrong, without any text of the database.
fn refused(mut fields: ErrorFields<'_>) -> Error {
    let code = fields
        .find_map(|field| {
            Ok((field.type_() == b'C')
                .then(|| String::from_utf8_lossy(field.value_bytes()).into_owned()))
        })
        .ok()
        .flatten();
    Error::Refused {
        code: code.unwrap_or_else(|| "unknown".to_owned()),
    }
}
