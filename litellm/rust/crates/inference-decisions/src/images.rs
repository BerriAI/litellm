//! The provider's image rules: media types, count and size, with remote images fetched into data
//! URLs for a provider that takes only inline ones

use std::collections::HashMap;
use std::time::{Duration, Instant};

use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{StreamExt, TryStreamExt};
use indexmap::IndexSet;
use litellm_error::Source;
use litellm_http::media::{DownloadPolicy, DownloadedMedia, MediaFetcher};
use litellm_llms::base_llm::decisions::{
    error::{DecisionsRefusal, ImageFetchFault},
    transformation::{
        image_media_type, input_images, ir_to_systemone_request, remote_image_urls,
        with_inlined_images, with_request_images_where,
    },
};
use litellm_llms_types::formats::decisions::DecisionsMedia;
use serde_json::Value;
use url::{Position, Url};

use crate::{
    Error,
    prepare::{PreparedCall, leaves_no_input},
    provider::DecisionsProvider,
    refuse,
    validate::{BASE64_MARKER, is_padded_base64},
};

const DEFAULT_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(15);
const DOWNLOAD_ATTEMPTS: usize = 3;
const GENERIC_CONTENT_TYPES: [&str; 2] = ["application/octet-stream", "binary/octet-stream"];
const MAX_DOWNLOAD_REDIRECTS: usize = 5;
const CONCURRENT_DOWNLOADS: usize = 4;

pub(crate) async fn checked(
    call: PreparedCall,
    fetcher: &MediaFetcher,
    max_download_bytes: u64,
) -> Result<PreparedCall, Error> {
    let downloads = Downloads {
        fetcher,
        max_bytes: max_download_bytes,
        timeout: call.timeout.unwrap_or(DEFAULT_DOWNLOAD_TIMEOUT),
    };
    let call = checked_count(checked_encoding(checked_types(call)?)?)?;
    let call = checked_types(inlined(call, &downloads).await?)?;
    checked_sizes(call)
}

fn checked_types(mut call: PreparedCall) -> Result<PreparedCall, Error> {
    let Some(allowed) = call.config.image_media_types() else {
        return Ok(call);
    };
    let unsupported: IndexSet<String> = input_images(&call.request.input)
        .iter()
        .filter_map(image_media_type)
        .filter(|media_type| !allowed.contains(&media_type.as_str()))
        .collect();
    if unsupported.is_empty() {
        return Ok(call);
    }
    let supported = with_request_images_where(&call.request, |image| {
        image_media_type(image).is_none_or(|media_type| allowed.contains(&media_type.as_str()))
    });
    if call.drop_params && !leaves_no_input(&supported.input) {
        call.request = supported;
        return Ok(call);
    }
    let mut allowed = allowed.to_vec();
    allowed.sort_unstable();
    Err(refuse(DecisionsRefusal::ImageTypes {
        provider: call.provider_name().to_owned(),
        allowed,
        got: unsupported.into_iter().collect(),
    }))
}

/// An image given as base64 text goes into an asset as it is, so the text has to be plain base64
fn checked_encoding(mut call: PreparedCall) -> Result<PreparedCall, Error> {
    if !call.config.sends_images_as_assets() {
        return Ok(call);
    }
    let fits = |image: &DecisionsMedia| match image {
        DecisionsMedia::Base64(media) => is_padded_base64(&media.base64, true),
        DecisionsMedia::Url(_) => true,
    };
    let unfit = input_images(&call.request.input)
        .iter()
        .filter(|image| !fits(image))
        .count();
    if unfit == 0 {
        return Ok(call);
    }
    let fitting = with_request_images_where(&call.request, fits);
    if call.drop_params && !leaves_no_input(&fitting.input) {
        call.request = fitting;
        return Ok(call);
    }
    Err(refuse(DecisionsRefusal::ImageEncoding {
        provider: call.provider_name().to_owned(),
        count: unfit,
    }))
}

fn checked_count(call: PreparedCall) -> Result<PreparedCall, Error> {
    let count = input_images(&call.request.input).len() + call.request.assets.len();
    match call.config.max_images() {
        Some(max) if count > max => Err(refuse(DecisionsRefusal::TooManyImages {
            provider: call.provider_name().to_owned(),
            max,
            got: count,
        })),
        _ => Ok(call),
    }
}

fn checked_sizes(call: PreparedCall) -> Result<PreparedCall, Error> {
    refused_sizes(&call).map_or(Ok(call), Err)
}

fn refused_sizes(call: &PreparedCall) -> Option<Error> {
    let sizes: Vec<usize> = input_images(&call.request.input)
        .iter()
        .map(decoded_bytes)
        .chain(
            call.request
                .assets
                .values()
                .map(|asset| decoded_base64_bytes(&asset.data_base64)),
        )
        .collect();
    let largest = sizes.iter().copied().max().unwrap_or_default();
    let total: usize = sizes.iter().sum();
    let provider = call.provider_name().to_owned();
    if let Some(max) = call.config.max_image_bytes()
        && largest > max
    {
        return Some(refuse(DecisionsRefusal::ImageTooLarge {
            provider,
            max,
            got: largest,
        }));
    }
    if let Some(max) = call.config.max_total_image_bytes()
        && total > max
    {
        return Some(refuse(DecisionsRefusal::ImagesTooLarge {
            provider,
            max,
            got: total,
        }));
    }
    None
}

/// What is left of Gemini's image budget for the images it fetches, once the inline ones are
/// counted. Every other provider fetches each image up to the download limit
fn remaining_image_bytes(call: &PreparedCall) -> Result<Option<u64>, Error> {
    let Some(total) = call.config.max_total_image_bytes() else {
        return Ok(None);
    };
    if !matches!(
        call.provider,
        DecisionsProvider::Gemini | DecisionsProvider::VertexAi
    ) {
        return Ok(None);
    }
    if let Some(refused) = refused_sizes(call) {
        return Err(refused);
    }
    let inline: usize = input_images(&call.request.input)
        .iter()
        .map(decoded_bytes)
        .sum();
    Ok(Some(total.saturating_sub(inline) as u64))
}

fn decoded_bytes(image: &DecisionsMedia) -> usize {
    let data = match image {
        DecisionsMedia::Base64(media) => media.base64.as_str(),
        DecisionsMedia::Url(url) => match url.to_ascii_lowercase().find(BASE64_MARKER) {
            Some(at) => &url[at + BASE64_MARKER.len()..],
            None => return 0,
        },
    };
    decoded_base64_bytes(data)
}

fn decoded_base64_bytes(data: &str) -> usize {
    data.trim_end_matches('=').len() * 3 / 4
}

async fn inlined(mut call: PreparedCall, downloads: &Downloads<'_>) -> Result<PreparedCall, Error> {
    if !call.config.inlines_remote_images() {
        return Ok(call);
    }
    let urls = remote_image_urls(&call.request.input);
    if urls.is_empty() {
        return Ok(call);
    }
    call.logged_body = Some(logged_body(&call)?);
    let data_urls = match remaining_image_bytes(&call)? {
        Some(remaining) => budgeted_data_urls(downloads, urls, remaining).await?,
        None => {
            futures_util::stream::iter(urls)
                .map(|url| async move {
                    let data = downloads.data_url(&url, downloads.max_bytes).await?;
                    Ok::<_, Error>((url, data))
                })
                .buffered(CONCURRENT_DOWNLOADS)
                .try_collect()
                .await?
        }
    };
    call.request.input = with_inlined_images(&call.request.input, &data_urls);
    Ok(call)
}

/// The body a host logs in place of one that carries fetched images. Gemini's is the System One
/// form of the request
fn logged_body(call: &PreparedCall) -> Result<Value, Error> {
    if matches!(
        call.provider,
        DecisionsProvider::Gemini | DecisionsProvider::VertexAi
    ) {
        return serde_json::to_value(ir_to_systemone_request(&call.model, &call.request))
            .map_err(|error| litellm_http::Error::request_body(error).into());
    }
    call.provider_body()
}

/// The images fetched one after another, each within what the ones before it left of `remaining`
async fn budgeted_data_urls(
    downloads: &Downloads<'_>,
    urls: Vec<String>,
    mut remaining: u64,
) -> Result<HashMap<String, String>, Error> {
    let mut data_urls = HashMap::new();
    for url in urls {
        let data = downloads
            .data_url(&url, remaining.min(downloads.max_bytes))
            .await?;
        let fetched = decoded_bytes(&DecisionsMedia::Url(data.clone())) as u64;
        remaining = remaining.saturating_sub(fetched);
        data_urls.insert(url, data);
    }
    Ok(data_urls)
}

/// How a call fetches its remote images: `timeout` covers every attempt at one image
struct Downloads<'a> {
    fetcher: &'a MediaFetcher,
    max_bytes: u64,
    timeout: Duration,
}

impl Downloads<'_> {
    async fn data_url(&self, url: &str, max_bytes: u64) -> Result<String, Error> {
        let parsed = Url::parse(url).map_err(|error| {
            unfetchable(
                ImageFetchFault::Rejected,
                url.split(['?', '#']).next().unwrap_or_default().to_owned(),
                Some(Source::new(error)),
            )
        })?;
        let location = format!(
            "{}://{}{}",
            parsed.scheme(),
            &parsed[Position::BeforeHost..Position::AfterPort],
            parsed.path()
        );
        let downloaded = self.fetched(&parsed, max_bytes).await.map_err(|error| {
            let fault = match error.download_status() {
                Some(status) => ImageFetchFault::Status(status),
                None if error.is_rejected_media() => ImageFetchFault::Rejected,
                None => ImageFetchFault::Unread,
            };
            unfetchable(fault, location.clone(), Some(Source::new(error)))
        })?;
        let content_type =
            image_content_type(parsed.path(), &downloaded.content_type, &downloaded.bytes)
                .ok_or_else(|| unfetchable(ImageFetchFault::Unread, location, None))?;
        Ok(format!(
            "data:{content_type}{BASE64_MARKER}{}",
            STANDARD.encode(&downloaded.bytes)
        ))
    }

    async fn fetched(
        &self,
        url: &Url,
        max_bytes: u64,
    ) -> Result<DownloadedMedia, litellm_http::Error> {
        let started = Instant::now();
        let mut attempt = 1;
        loop {
            let policy = DownloadPolicy {
                timeout: self.timeout.saturating_sub(started.elapsed()),
                max_bytes,
                max_redirects: MAX_DOWNLOAD_REDIRECTS,
            };
            match self.fetcher.fetch(url.clone(), policy).await {
                Err(error) if error.is_unreachable_media() && attempt < DOWNLOAD_ATTEMPTS => {
                    attempt += 1;
                }
                outcome => return outcome,
            }
        }
    }
}

fn unfetchable(fault: ImageFetchFault, location: String, cause: Option<Source>) -> Error {
    refuse(DecisionsRefusal::ImageFetch {
        fault,
        location,
        cause,
    })
}

/// The type the server names, else the URL path's image extension, else the bytes' signature
fn image_content_type(path: &str, header: &str, bytes: &[u8]) -> Option<String> {
    let header = header.to_ascii_lowercase();
    if !GENERIC_CONTENT_TYPES.contains(&header.as_str()) {
        return Some(header);
    }
    mime_guess::from_path(path)
        .first()
        .filter(|mime| mime.type_() == mime_guess::mime::IMAGE)
        .map(|mime| mime.essence_str().to_owned())
        .or_else(|| sniffed_image_type(bytes).map(str::to_owned))
}

fn sniffed_image_type(bytes: &[u8]) -> Option<&'static str> {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => Some("image/png"),
        [0xFF, 0xD8, 0xFF, ..] => Some("image/jpeg"),
        [b'G', b'I', b'F', b'8', ..] => Some("image/gif"),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => Some("image/webp"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use litellm_llms::ErrorDetail;
    use litellm_llms_types::formats::decisions::DecisionsBase64Media;
    use rstest::rstest;
    use serde_json::json;

    use crate::test_support::{prepared, request, systemone};

    fn cloudflare_call(images: Vec<String>) -> PreparedCall {
        prepared(request(
            "cloudflare/@cf/judge",
            systemone(json!({
                "model": "judge",
                "state": "s",
                "images": images,
                "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
            })),
        ))
        .unwrap()
    }

    fn png(bytes: usize) -> String {
        format!("data:image/png;base64,{}", "A".repeat(bytes / 3 * 4))
    }

    fn refusal(result: Result<PreparedCall, Error>) -> DecisionsRefusal {
        match result.err().unwrap() {
            Error::Llm(litellm_llms::Error::InvalidRequest(ErrorDetail::Decisions(refusal))) => {
                refusal
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[rstest]
    fn an_image_type_the_provider_cannot_take_is_refused() {
        let call = cloudflare_call(vec![png(3), "data:image/gif;base64,AAAA".to_owned()]);

        assert!(matches!(
            refusal(checked_types(call)),
            DecisionsRefusal::ImageTypes { got, .. } if got == ["image/gif"]
        ));
    }

    #[rstest]
    fn more_images_than_the_provider_takes_are_refused() {
        let call = cloudflare_call(vec![png(3); 5]);

        assert_eq!(
            refusal(checked_count(call)),
            DecisionsRefusal::TooManyImages {
                provider: "cloudflare".to_owned(),
                max: 4,
                got: 5,
            }
        );
    }

    fn eevo_call(drop_params: bool, base64: &[&str]) -> PreparedCall {
        let images: Vec<_> = base64
            .iter()
            .map(|base64| json!({"content_type": "image/png", "base64": base64}))
            .collect();
        PreparedCall {
            drop_params,
            ..prepared(request(
                "eevo/eevo-1",
                systemone(json!({
                    "model": "judge",
                    "state": "s",
                    "images": images,
                    "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
                })),
            ))
            .unwrap()
        }
    }

    #[rstest]
    fn image_base64_an_asset_cannot_hold_is_refused() {
        let call = eevo_call(false, &["iVBORw0KGgo=\n", "iVBO", "!!"]);

        assert_eq!(
            refusal(checked_encoding(call)).to_string(),
            "eevo takes image base64 only in the base64 alphabet, and 2 image(s) have other characters, such as a line break"
        );
    }

    #[rstest]
    fn drop_params_leaves_out_image_base64_an_asset_cannot_hold() {
        let call = checked_encoding(eevo_call(true, &["iVBO\n", "iVBO"])).unwrap();

        assert_eq!(input_images(&call.request.input).len(), 1);
        assert_eq!(call.request.dropped_image_positions, [1].into());
    }

    fn bivia_call(images: usize, assets: Vec<String>) -> PreparedCall {
        let assets: serde_json::Map<_, _> = assets
            .into_iter()
            .enumerate()
            .map(|(index, data)| {
                (
                    index.to_string(),
                    json!({"format": "png", "data_base64": data}),
                )
            })
            .collect();
        prepared(request(
            "bivia/dec-1",
            systemone(json!({
                "model": "judge",
                "state": "s",
                "images": vec!["https://example.com/a.png"; images],
                "assets": assets,
                "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
            })),
        ))
        .unwrap()
    }

    #[rstest]
    #[case::as_many_as_it_takes(1, None)]
    #[case::one_too_many(2, Some(17))]
    fn assets_count_as_images(#[case] assets: usize, #[case] refused: Option<usize>) {
        let checked = checked_count(bivia_call(15, vec!["AAAA".to_owned(); assets]));

        assert_eq!(
            checked.is_err().then(|| refusal(checked)),
            refused.map(|got| DecisionsRefusal::TooManyImages {
                provider: "bivia".to_owned(),
                max: 16,
                got,
            })
        );
    }

    #[rstest]
    fn an_asset_larger_than_an_image_can_be_is_refused() {
        let asset = "A".repeat((25 * 1024 * 1024 + 3) / 3 * 4);

        assert_eq!(
            refusal(checked_sizes(bivia_call(0, vec![asset]))),
            DecisionsRefusal::ImageTooLarge {
                provider: "bivia".to_owned(),
                max: 26_214_400,
                got: 26_214_402,
            }
        );
    }

    #[rstest]
    #[case::one_too_large(vec![png(4 * 1024 * 1024 + 3)], "ImageTooLarge")]
    #[case::too_large_together(vec![png(3 * 1024 * 1024); 3], "ImagesTooLarge")]
    fn images_larger_than_the_provider_takes_are_refused(
        #[case] images: Vec<String>,
        #[case] refused_as: &str,
    ) {
        let refused = refusal(checked_sizes(cloudflare_call(images)));

        assert_eq!(
            match refused {
                DecisionsRefusal::ImageTooLarge { .. } => "ImageTooLarge",
                DecisionsRefusal::ImagesTooLarge { .. } => "ImagesTooLarge",
                _ => "other",
            },
            refused_as
        );
    }

    #[rstest]
    fn images_within_the_limits_pass() {
        let call = cloudflare_call(vec![png(3 * 1024 * 1024); 2]);

        assert_eq!(
            input_images(
                &checked_sizes(checked_count(call).unwrap())
                    .unwrap()
                    .request
                    .input
            )
            .len(),
            2
        );
    }

    #[rstest]
    #[case::header("/x", "image/png", b"", Some("image/png"))]
    #[case::extension("/x.webp", "application/octet-stream", b"", Some("image/webp"))]
    #[case::signature(
        "/x",
        "application/octet-stream",
        b"\xFF\xD8\xFF\xE0",
        Some("image/jpeg")
    )]
    #[case::page_at_an_image_path("/x.png", "Text/HTML", b"<html>", Some("text/html"))]
    #[case::generic("/x.webp", "binary/octet-stream", b"", Some("image/webp"))]
    #[case::unknown("/x.txt", "application/octet-stream", b"hello", None)]
    fn a_fetched_image_type_comes_from_header_then_path_then_bytes(
        #[case] path: &str,
        #[case] header: &str,
        #[case] bytes: &[u8],
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(image_content_type(path, header, bytes).as_deref(), expected);
    }

    #[rstest]
    #[case::data_url(DecisionsMedia::Url("data:image/png;BASE64,AAAAAA==".to_owned()), 4)]
    #[case::remote(DecisionsMedia::Url("https://a/b.png".to_owned()), 0)]
    #[case::media(DecisionsMedia::Base64(DecisionsBase64Media { content_type: "image/png".to_owned(), base64: "AAAAAAAA".to_owned() }), 6)]
    fn image_bytes_are_counted_from_the_base64(
        #[case] image: DecisionsMedia,
        #[case] bytes: usize,
    ) {
        assert_eq!(decoded_bytes(&image), bytes);
    }
}
