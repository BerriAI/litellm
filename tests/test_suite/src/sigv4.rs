//! AWS Signature Version 4 verification for destinations that stand in for S3, SQS and the
//! like. Verifies what a sender computed from the request as the receiver saw it. The path is
//! encoded once (the S3 form), which is also what the published `get-vanilla` vector uses.

use axum::http::HeaderMap;
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

const ALGORITHM: &str = "AWS4-HMAC-SHA256";
const TERMINATOR: &str = "aws4_request";
const UNSIGNED_PAYLOAD: &str = "UNSIGNED-PAYLOAD";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigV4Credentials {
    pub access_key: String,
    pub secret_key: String,
    pub region: String,
    pub service: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SigV4Error {
    #[error("no Authorization header")]
    MissingAuthorization,
    #[error("the Authorization header is malformed")]
    Malformed,
    #[error("unknown access key")]
    WrongAccessKey,
    #[error("the credential scope does not match the date, region or service")]
    WrongScope,
    #[error("the request has no usable x-amz-date")]
    MissingDate,
    #[error("signed header `{0}` is missing from the request")]
    MissingSignedHeader(String),
    #[error("x-amz-content-sha256 does not match the body")]
    PayloadHashMismatch,
    #[error("the signature does not match")]
    SignatureMismatch,
}

/// The request as the receiver saw it: `uri` is the path with its query string.
pub struct SignedRequest<'a> {
    pub method: &'a str,
    pub uri: &'a str,
    pub headers: &'a HeaderMap,
    pub body: &'a [u8],
}

struct Parsed<'a> {
    access_key: &'a str,
    date: &'a str,
    region: &'a str,
    service: &'a str,
    signed_headers: Vec<&'a str>,
    signature: &'a str,
}

fn mac(key: &[u8]) -> Result<Hmac<Sha256>, SigV4Error> {
    <Hmac<Sha256> as Mac>::new_from_slice(key).map_err(|_| SigV4Error::Malformed)
}

fn hmac_bytes(key: &[u8], data: &[u8]) -> Result<Vec<u8>, SigV4Error> {
    let mut mac = mac(key)?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

fn sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn parse(authorization: &str) -> Result<Parsed<'_>, SigV4Error> {
    let rest = authorization
        .strip_prefix(ALGORITHM)
        .and_then(|rest| rest.strip_prefix(' '))
        .ok_or(SigV4Error::Malformed)?;
    let (mut credential, mut signed, mut signature) = (None, None, None);
    for part in rest.split(',') {
        let (name, value) = part.trim().split_once('=').ok_or(SigV4Error::Malformed)?;
        let slot = match name {
            "Credential" => &mut credential,
            "SignedHeaders" => &mut signed,
            "Signature" => &mut signature,
            _ => return Err(SigV4Error::Malformed),
        };
        if slot.replace(value).is_some() {
            return Err(SigV4Error::Malformed);
        }
    }
    let scope: Vec<&str> = credential
        .ok_or(SigV4Error::Malformed)?
        .split('/')
        .collect();
    let &[access_key, date, region, service, terminator] = scope.as_slice() else {
        return Err(SigV4Error::Malformed);
    };
    if terminator != TERMINATOR {
        return Err(SigV4Error::Malformed);
    }
    Ok(Parsed {
        access_key,
        date,
        region,
        service,
        signed_headers: signed.ok_or(SigV4Error::Malformed)?.split(';').collect(),
        signature: signature.ok_or(SigV4Error::Malformed)?,
    })
}

fn percent_decode(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while let Some(&byte) = bytes.get(index) {
        let decoded = (byte == b'%')
            .then(|| bytes.get(index + 1..index + 3))
            .flatten()
            .and_then(|pair| std::str::from_utf8(pair).ok())
            .and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match decoded {
            Some(value) => {
                out.push(value);
                index += 3;
            }
            None => {
                out.push(byte);
                index += 1;
            }
        }
    }
    out
}

fn uri_encode(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                char::from(*byte).to_string()
            }
            other => format!("%{other:02X}"),
        })
        .collect()
}

fn canonical_path(path: &str) -> String {
    if path.is_empty() {
        return "/".to_owned();
    }
    path.split('/')
        .map(|segment| uri_encode(&percent_decode(segment)))
        .collect::<Vec<_>>()
        .join("/")
}

fn canonical_query(query: &str) -> String {
    let mut pairs: Vec<(String, String)> = query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (
                uri_encode(&percent_decode(key)),
                uri_encode(&percent_decode(value)),
            )
        })
        .collect();
    pairs.sort();
    pairs
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join("&")
}

fn canonical_headers(headers: &HeaderMap, signed: &[&str]) -> Result<String, SigV4Error> {
    let mut out = String::new();
    for name in signed {
        let values: Vec<&str> = headers
            .get_all(*name)
            .iter()
            .map(|value| value.to_str().map_err(|_| SigV4Error::Malformed))
            .collect::<Result<_, _>>()?;
        if values.is_empty() {
            return Err(SigV4Error::MissingSignedHeader((*name).to_owned()));
        }
        let joined = values.join(",");
        out.push_str(&format!(
            "{name}:{}\n",
            joined.split_whitespace().collect::<Vec<_>>().join(" ")
        ));
    }
    Ok(out)
}

fn payload_hash(headers: &HeaderMap, body: &[u8]) -> Result<String, SigV4Error> {
    let computed = sha256_hex(body);
    match headers
        .get("x-amz-content-sha256")
        .map(|value| value.to_str().map_err(|_| SigV4Error::Malformed))
        .transpose()?
    {
        None => Ok(computed),
        Some(UNSIGNED_PAYLOAD) => Ok(UNSIGNED_PAYLOAD.to_owned()),
        Some(declared) if declared == computed => Ok(computed),
        Some(_) => Err(SigV4Error::PayloadHashMismatch),
    }
}

fn amz_date(headers: &HeaderMap) -> Result<&str, SigV4Error> {
    headers
        .get("x-amz-date")
        .and_then(|value| value.to_str().ok())
        .filter(|date| date.len() == 16)
        .ok_or(SigV4Error::MissingDate)
}

fn expected_signature(
    secret_key: &str,
    scope: (&str, &str, &str),
    request: &SignedRequest<'_>,
    signed: &[&str],
) -> Result<Vec<u8>, SigV4Error> {
    let (date, region, service) = scope;
    let (path, query) = request.uri.split_once('?').unwrap_or((request.uri, ""));
    let canonical = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        request.method,
        canonical_path(path),
        canonical_query(query),
        canonical_headers(request.headers, signed)?,
        signed.join(";"),
        payload_hash(request.headers, request.body)?,
    );
    let string_to_sign = format!(
        "{ALGORITHM}\n{}\n{date}/{region}/{service}/{TERMINATOR}\n{}",
        amz_date(request.headers)?,
        sha256_hex(canonical.as_bytes())
    );
    let mut key = hmac_bytes(format!("AWS4{secret_key}").as_bytes(), date.as_bytes())?;
    for part in [region, service, TERMINATOR] {
        key = hmac_bytes(&key, part.as_bytes())?;
    }
    hmac_bytes(&key, string_to_sign.as_bytes())
}

/// The `Authorization` value a sender with `credentials` produces for `request` over `signed`
/// headers (lower case, sorted, including `host` and `x-amz-date`).
pub fn authorization(
    credentials: &SigV4Credentials,
    request: &SignedRequest<'_>,
    signed: &[&str],
) -> Result<String, SigV4Error> {
    let date = amz_date(request.headers)?
        .get(..8)
        .ok_or(SigV4Error::MissingDate)?;
    let signature = expected_signature(
        &credentials.secret_key,
        (date, &credentials.region, &credentials.service),
        request,
        signed,
    )?;
    Ok(format!(
        "{ALGORITHM} Credential={}/{date}/{}/{}/{TERMINATOR}, SignedHeaders={}, Signature={}",
        credentials.access_key,
        credentials.region,
        credentials.service,
        signed.join(";"),
        hex::encode(signature)
    ))
}

/// Accepts the request when its `Authorization` header is a valid signature of it by
/// `credentials`, compared in constant time.
pub fn verify(
    credentials: &SigV4Credentials,
    request: &SignedRequest<'_>,
) -> Result<(), SigV4Error> {
    let header = request
        .headers
        .get(axum::http::header::AUTHORIZATION)
        .ok_or(SigV4Error::MissingAuthorization)?
        .to_str()
        .map_err(|_| SigV4Error::Malformed)?;
    let parsed = parse(header)?;
    if parsed.access_key != credentials.access_key {
        return Err(SigV4Error::WrongAccessKey);
    }
    let request_date = amz_date(request.headers)?;
    if parsed.region != credentials.region
        || parsed.service != credentials.service
        || request_date.get(..8) != Some(parsed.date)
    {
        return Err(SigV4Error::WrongScope);
    }
    for required in ["host", "x-amz-date"] {
        if !parsed.signed_headers.contains(&required) {
            return Err(SigV4Error::MissingSignedHeader(required.to_owned()));
        }
    }
    let expected = expected_signature(
        &credentials.secret_key,
        (parsed.date, parsed.region, parsed.service),
        request,
        &parsed.signed_headers,
    )?;
    let presented = hex::decode(parsed.signature).map_err(|_| SigV4Error::Malformed)?;
    if constant_time_eq(&expected, &presented) {
        Ok(())
    } else {
        Err(SigV4Error::SignatureMismatch)
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .fold(0u8, |diff, (a, b)| diff | (a ^ b))
            == 0
}
