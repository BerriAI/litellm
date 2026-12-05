//! A database url respelled for Prisma.
//!
//! Operators write a url's TLS settings in libpq's spelling or in Prisma's. Prisma reads only its own, and on a
//! libpq-spelled url it connects without checking the certificate. Only the Python host runs Prisma, so this
//! module is deleted with it.

use std::borrow::Cow;

use url::{Url, form_urlencoded};

use crate::{
    Error,
    location::{DEFAULT_PORT, host_name, with_a_host},
    params::{Params, SslModeText, key},
    tls::{STRICT, Tls},
};

/// Prisma's url for migrations, which only Prisma reads.
pub const DIRECT_URL: &str = "DIRECT_URL";

/// The root certificate file Prisma is handed, with the server it has to verify. Prisma loads a single
/// certificate from the file, so a host may give `PrismaUrl::render` one that holds only that server's root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootCert {
    pub path: String,
    pub host: String,
    pub port: u16,
}

/// A url that asks for a verified connection in libpq's spelling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrismaUrl<'a> {
    head: &'a str,
    kept: Vec<Cow<'a, str>>,
    tail: &'a str,
    root_cert: Option<RootCert>,
    strict: bool,
}

impl<'a> PrismaUrl<'a> {
    /// `None` when Prisma reads the url the way it was written, so the host hands it over untouched.
    pub fn read(setting: &'static str, url: &'a str) -> Result<Option<Self>, Error> {
        let (address, tail) = url.split_at(url.find('#').unwrap_or(url.len()));
        let Some((head, query)) = address.split_once('?') else {
            return Ok(None);
        };
        let params = Params::from_query(setting, query)?;
        if !params.verifies_in_libpq() {
            return Ok(None);
        }
        let server = Url::parse(&with_a_host(url).0).map_err(|_| Error::Url { setting })?;
        let tls = Tls::read(&params);
        let unpinned = params.sslcert.is_none().then_some(tls.root_cert).flatten();
        Ok(Some(Self {
            head,
            kept: query.split('&').filter_map(respelled).collect(),
            tail,
            root_cert: unpinned.map(|path| RootCert {
                path: path.to_owned(),
                host: host_name(&server),
                port: server.port().unwrap_or(DEFAULT_PORT),
            }),
            strict: tls.strict && params.sslaccept.is_none(),
        }))
    }

    /// The root certificate the url names in libpq's spelling, unless it also pins Prisma's own.
    pub fn root_cert(&self) -> Option<&RootCert> {
        self.root_cert.as_ref()
    }

    /// The url in Prisma's spelling, with `pinned` in place of the root certificate file when the host made one.
    pub fn render(&self, pinned: Option<&str>) -> String {
        let root_cert = self
            .root_cert
            .as_ref()
            .map(|root| pair(key!(sslcert), pinned.unwrap_or(&root.path)));
        let strict = self.strict.then(|| pair(key!(sslaccept), STRICT));
        let query: Vec<&str> = self
            .kept
            .iter()
            .map(Cow::as_ref)
            .chain(root_cert.as_deref())
            .chain(strict.as_deref())
            .collect();
        format!("{}?{}{}", self.head, query.join("&"), self.tail)
    }
}

/// One `key=value` of the query as Prisma reads it, `None` for the root certificate it takes under another name.
fn respelled(segment: &str) -> Option<Cow<'_, str>> {
    let Some((name, value)) = form_urlencoded::parse(segment.as_bytes()).next() else {
        return Some(Cow::Borrowed(segment));
    };
    if name == key!(sslrootcert) {
        return None;
    }
    let verifies = name == key!(sslmode)
        && value
            .parse::<SslModeText>()
            .is_ok_and(SslModeText::verifies);
    Some(match verifies {
        true => Cow::Owned(pair(key!(sslmode), SslModeText::Require.into())),
        false => Cow::Borrowed(segment),
    })
}

fn pair(name: &str, value: &str) -> String {
    form_urlencoded::Serializer::new(String::new())
        .append_pair(name, value)
        .finish()
}
