//! `prometheus_client`'s gzip negotiation for a response a handler writes itself.

use std::io::Write;

use axum::http::{HeaderMap, header};
use flate2::{Compression, write::GzEncoder};

/// `prometheus_client.exposition.gzip_accepted`: whether an `Accept-Encoding` entry names gzip,
/// whatever its quality.
pub(crate) fn is_gzip_accepted(headers: &HeaderMap) -> bool {
    headers
        .get_all(header::ACCEPT_ENCODING)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .any(|accepted| {
            accepted
                .split(';')
                .next()
                .is_some_and(|encoding| encoding.trim().eq_ignore_ascii_case("gzip"))
        })
}

/// `text` gzipped at the default level.
pub(crate) fn gzip_bytes(text: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(text)?;
    encoder.finish()
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use axum::http::HeaderValue;
    use flate2::read::GzDecoder;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::gzip(&["gzip"], true)]
    #[case::among_others_with_a_quality(&["deflate, GZIP;q=0.5"], true)]
    #[case::in_a_second_header(&["br", "gzip"], true)]
    #[case::another_encoding(&["deflate, br"], false)]
    #[case::a_name_that_only_contains_it(&["x-gzip"], false)]
    #[case::none(&[], false)]
    fn gzip_is_accepted_when_an_entry_names_it(#[case] values: &[&str], #[case] expected: bool) {
        let headers: HeaderMap = values
            .iter()
            .map(|value| {
                (
                    header::ACCEPT_ENCODING,
                    HeaderValue::from_str(value).unwrap(),
                )
            })
            .collect();
        assert_eq!(is_gzip_accepted(&headers), expected);
    }

    #[rstest]
    fn gzipped_text_decodes_back() {
        let mut text = String::new();
        GzDecoder::new(gzip_bytes(b"metrics").unwrap().as_slice())
            .read_to_string(&mut text)
            .unwrap();
        assert_eq!(text, "metrics");
    }
}
