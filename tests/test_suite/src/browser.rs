//! A scripted browser for IdP login flows (plan D18): a host-keyed cookie jar and manual
//! redirects over `infra-http`. Everything it fetches is untrusted data: bodies are capped,
//! parsed by a small tag scanner that never evaluates anything, and only addresses inside the
//! caller's allow-list can be reached.

use std::collections::BTreeMap;
use std::time::Duration;

use bytes::Bytes;
use http::header::{CONTENT_TYPE, COOKIE, SET_COOKIE};
use http::{HeaderMap, Method, Request, StatusCode};
use ipnet::IpNet;
use litellm_infra_http::{HttpClients, HttpConfig, PoolKey, TlsProfile, UrlPolicy};
use litellm_util::secret::SecretValue;
use url::Url;

use crate::SupportError;

const MAX_REDIRECTS: usize = 10;
const MAX_BODY: usize = 4 * 1024 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const POOL_PURPOSE: &str = "test-browser";

/// One HTTP exchange: the URL it was sent to and what came back.
#[derive(Debug, Clone)]
pub struct Page {
    pub url: Url,
    pub status: u16,
    /// The absolute `Location` of a 3xx response.
    pub location: Option<Url>,
    pub body: String,
}

/// The auto-submitted form of a SAML HTTP-POST binding response.
#[derive(Debug, Clone)]
pub struct SamlPost {
    pub acs: Url,
    pub saml_response: String,
    pub relay_state: Option<String>,
}

pub struct Browser {
    clients: HttpClients,
    allow: Vec<IpNet>,
    jar: BTreeMap<(String, String), String>,
}

impl Browser {
    /// A browser that reaches only the internal networks in `allow` plus public addresses.
    pub fn new(allow: Vec<IpNet>) -> Result<Browser, SupportError> {
        let clients = HttpClients::new(HttpConfig {
            request_timeout: REQUEST_TIMEOUT,
            ..HttpConfig::default()
        })?;
        Ok(Browser {
            clients,
            allow,
            jar: BTreeMap::new(),
        })
    }

    /// One GET; redirects are reported in [`Page::location`], not followed.
    pub async fn get(&mut self, url: &Url) -> Result<Page, SupportError> {
        self.exchange(Method::GET, url, None).await
    }

    /// One form POST (`application/x-www-form-urlencoded`).
    pub async fn post_form(
        &mut self,
        url: &Url,
        fields: &[(&str, &str)],
    ) -> Result<Page, SupportError> {
        let body = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(fields)
            .finish();
        self.exchange(Method::POST, url, Some(body)).await
    }

    /// Follows redirects with GET until the response has no redirect or its target satisfies
    /// `stop_at` (for example the relying party's callback URL). More than 10 hops is an error.
    pub async fn follow(
        &mut self,
        mut page: Page,
        stop_at: impl Fn(&Url) -> bool,
    ) -> Result<Page, SupportError> {
        for _ in 0..MAX_REDIRECTS {
            match page.location.clone() {
                Some(next) if !stop_at(&next) => page = self.get(&next).await?,
                _ => return Ok(page),
            }
        }
        match &page.location {
            Some(next) if !stop_at(next) => Err(SupportError::Idp(format!(
                "more than {MAX_REDIRECTS} redirects"
            ))),
            _ => Ok(page),
        }
    }

    /// Submits the Keycloak login form (`kc-form-login`) found in `page`.
    pub async fn keycloak_login(
        &mut self,
        page: &Page,
        username: &str,
        password: &SecretValue,
    ) -> Result<Page, SupportError> {
        let form = parse_forms(&page.body)
            .into_iter()
            .find(|f| f.attr("id") == Some("kc-form-login"))
            .ok_or_else(|| SupportError::Idp("no kc-form-login form on the page".to_owned()))?;
        let action = form
            .attr("action")
            .ok_or_else(|| SupportError::Idp("kc-form-login has no action".to_owned()))?;
        let action = page
            .url
            .join(action)
            .map_err(|e| SupportError::Idp(format!("kc-form-login action is not a url: {e}")))?;
        let mut fields = form
            .hidden_fields()
            .into_iter()
            .filter(|(name, _)| name != "username" && name != "password")
            .collect::<Vec<_>>();
        fields.push(("username".to_owned(), username.to_owned()));
        fields.push(("password".to_owned(), password.expose().to_owned()));
        let borrowed = fields
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_str()))
            .collect::<Vec<_>>();
        self.post_form(&action, &borrowed).await
    }

    async fn exchange(
        &mut self,
        method: Method,
        url: &Url,
        form_body: Option<String>,
    ) -> Result<Page, SupportError> {
        let origin = PoolKey::origin_of(url)
            .ok_or_else(|| SupportError::Idp("url has no host or port".to_owned()))?;
        let client = self.clients.client(
            PoolKey {
                purpose: POOL_PURPOSE.to_owned(),
                origin,
                tls: TlsProfile::Default,
                credential: None,
            },
            UrlPolicy::with_allowed(self.allow.clone()),
        )?;
        let host = url.host_str().unwrap_or_default().to_owned();
        let mut builder = Request::builder().method(method).uri(url.as_str());
        if let Some(cookie) = self.cookie_header(&host) {
            builder = builder.header(COOKIE, cookie);
        }
        if form_body.is_some() {
            builder = builder.header(CONTENT_TYPE, "application/x-www-form-urlencoded");
        }
        let request = builder
            .body(Bytes::from(form_body.unwrap_or_default()))
            .map_err(|e| SupportError::Idp(format!("request build failed: {e}")))?;
        let (status, headers, body) = exchange(&client, request).await?;
        self.store_cookies(&host, &headers);
        let location = redirect_target(status, &headers, url);
        Ok(Page {
            url: url.clone(),
            status: status.as_u16(),
            location,
            body: String::from_utf8_lossy(&body).into_owned(),
        })
    }

    fn cookie_header(&self, host: &str) -> Option<String> {
        let pairs = self
            .jar
            .iter()
            .filter(|((h, _), _)| h == host)
            .map(|((_, name), value)| format!("{name}={value}"))
            .collect::<Vec<_>>();
        (!pairs.is_empty()).then(|| pairs.join("; "))
    }

    fn store_cookies(&mut self, host: &str, headers: &HeaderMap) {
        for raw in headers.get_all(SET_COOKIE) {
            let Ok(raw) = raw.to_str() else { continue };
            let mut parts = raw.split(';');
            let Some((name, value)) = parts.next().and_then(|p| p.split_once('=')) else {
                continue;
            };
            let expired = parts.any(|attr| {
                attr.trim().split_once('=').is_some_and(|(k, v)| {
                    k.eq_ignore_ascii_case("max-age")
                        && v.trim().parse::<i64>().is_ok_and(|age| age <= 0)
                })
            });
            let key = (host.to_owned(), name.trim().to_owned());
            if expired || value.trim().is_empty() {
                self.jar.remove(&key);
            } else {
                self.jar.insert(key, value.trim().to_owned());
            }
        }
    }
}

fn redirect_target(status: StatusCode, headers: &HeaderMap, base: &Url) -> Option<Url> {
    if !status.is_redirection() {
        return None;
    }
    let location = headers.get(http::header::LOCATION)?.to_str().ok()?;
    base.join(location).ok()
}

/// The auto-submitted HTTP-POST binding form in `page`: the form holding a `SAMLResponse`.
pub fn saml_post_form(page: &Page) -> Result<SamlPost, SupportError> {
    let form = parse_forms(&page.body)
        .into_iter()
        .find(|f| f.hidden_fields().iter().any(|(n, _)| n == "SAMLResponse"))
        .ok_or_else(|| SupportError::Idp("no SAMLResponse form on the page".to_owned()))?;
    let action = form
        .attr("action")
        .ok_or_else(|| SupportError::Idp("SAML form has no action".to_owned()))?;
    let acs = page
        .url
        .join(action)
        .map_err(|e| SupportError::Idp(format!("SAML form action is not a url: {e}")))?;
    let field = |name: &str| {
        form.hidden_fields()
            .into_iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v)
    };
    let saml_response = field("SAMLResponse")
        .ok_or_else(|| SupportError::Idp("SAMLResponse vanished".to_owned()))?;
    Ok(SamlPost {
        acs,
        saml_response,
        relay_state: field("RelayState"),
    })
}

struct Form {
    attrs: Vec<(String, String)>,
    inputs: Vec<Vec<(String, String)>>,
}

impl Form {
    fn attr(&self, name: &str) -> Option<&str> {
        lookup(&self.attrs, name)
    }

    fn hidden_fields(&self) -> Vec<(String, String)> {
        self.inputs
            .iter()
            .filter(|input| lookup(input, "type").is_none_or(|t| t.eq_ignore_ascii_case("hidden")))
            .filter_map(|input| {
                let name = lookup(input, "name")?;
                Some((
                    name.to_owned(),
                    lookup(input, "value").unwrap_or_default().to_owned(),
                ))
            })
            .collect()
    }
}

fn lookup<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

/// Forms and their `<input>` attributes, in document order. Comments and `<script>` /
/// `<style>` contents are skipped; nothing is executed or fetched.
fn parse_forms(html: &str) -> Vec<Form> {
    let mut forms: Vec<Form> = Vec::new();
    let mut open = false;
    let mut rest = html;
    while let Some(start) = rest.find('<') {
        rest = &rest[start..];
        if let Some(after) = rest.strip_prefix("<!--") {
            rest = after.find("-->").map_or("", |end| &after[end + 3..]);
            continue;
        }
        let end = tag_end(rest);
        let (tag, tail) = rest.split_at(end);
        rest = tail;
        let lower_name = tag_name(tag);
        match lower_name.as_str() {
            "script" | "style" => {
                let closing = format!("</{lower_name}");
                rest = find_ci(rest, &closing).map_or("", |at| &rest[at..]);
            }
            "form" => {
                forms.push(Form {
                    attrs: parse_attrs(tag),
                    inputs: Vec::new(),
                });
                open = true;
            }
            "/form" => open = false,
            "input" if open => {
                if let Some(form) = forms.last_mut() {
                    form.inputs.push(parse_attrs(tag));
                }
            }
            _ => {}
        }
    }
    forms
}

/// Byte length of the tag starting at `s[0] == '<'`, honouring quoted attribute values.
fn tag_end(s: &str) -> usize {
    let mut quote: Option<char> = None;
    for (i, c) in s.char_indices() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (None, '"' | '\'') => quote = Some(c),
            (None, '>') => return i + 1,
            _ => {}
        }
    }
    s.len()
}

fn tag_name(tag: &str) -> String {
    tag.trim_start_matches('<')
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != '>')
        .collect::<String>()
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    haystack
        .to_ascii_lowercase()
        .find(&needle.to_ascii_lowercase())
}

fn parse_attrs(tag: &str) -> Vec<(String, String)> {
    let inner = tag
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim_end_matches('/');
    let mut chars = inner.char_indices().peekable();
    while let Some(&(_, c)) = chars.peek() {
        if c.is_whitespace() {
            break;
        }
        chars.next();
    }
    let mut attrs = Vec::new();
    loop {
        while chars
            .next_if(|(_, c)| c.is_whitespace() || *c == '/')
            .is_some()
        {}
        let Some(&(name_start, _)) = chars.peek() else {
            break;
        };
        let mut name_end = inner.len();
        while let Some(&(i, c)) = chars.peek() {
            if c == '=' || c.is_whitespace() {
                name_end = i;
                break;
            }
            chars.next();
        }
        let name = inner[name_start..name_end].to_ascii_lowercase();
        while chars.next_if(|(_, c)| c.is_whitespace()).is_some() {}
        if chars.next_if(|(_, c)| *c == '=').is_none() {
            attrs.push((name, String::new()));
            continue;
        }
        while chars.next_if(|(_, c)| c.is_whitespace()).is_some() {}
        let value = match chars.peek().copied() {
            Some((i, q @ ('"' | '\''))) => {
                chars.next();
                let from = i + 1;
                let mut to = inner.len();
                for (j, c) in chars.by_ref() {
                    if c == q {
                        to = j;
                        break;
                    }
                }
                &inner[from..to]
            }
            Some((from, _)) => {
                let mut to = inner.len();
                while let Some(&(j, c)) = chars.peek() {
                    if c.is_whitespace() {
                        to = j;
                        break;
                    }
                    chars.next();
                }
                &inner[from..to]
            }
            None => "",
        };
        attrs.push((name, decode_entities(value)));
    }
    attrs
}

fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let decoded = rest
            .find(';')
            .filter(|end| *end <= 10)
            .and_then(|end| entity(&rest[1..end]).map(|c| (c, end + 1)));
        match decoded {
            Some((c, len)) => {
                out.push(c);
                rest = &rest[len..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn entity(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let digits = name.strip_prefix('#')?;
            let code = match digits.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => digits.parse().ok()?,
            };
            char::from_u32(code)
        }
    }
}

/// One request/response exchange over `client` with the body capped at 4 MiB.
pub(crate) async fn exchange(
    client: &litellm_infra_http::OutboundClient,
    request: Request<Bytes>,
) -> Result<(StatusCode, HeaderMap, Bytes), SupportError> {
    let response = client.send(request).await?;
    let (status, headers) = (response.status, response.headers.clone());
    let body = response.bytes_limited(MAX_BODY).await?;
    Ok((status, headers, body))
}
