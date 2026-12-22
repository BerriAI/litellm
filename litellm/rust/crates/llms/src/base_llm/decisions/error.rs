//! Why a Decisions request is refused before anything is sent. Each is the caller's fault and
//! surfaces as a 400

use litellm_python_compat::json::loaded_repr;
use serde_json::json;

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecisionsRefusal {
    #[error("Invalid Decisions request: {}", litellm_error::Report::new(.0))]
    Invalid(RequestFault),
    #[error("A model name is required for the Decisions API")]
    MissingModel,
    #[error("{reason}")]
    Model { reason: String },
    #[error("{message}")]
    MissingApiBase { message: String },
    #[error("{reason}")]
    Connection { reason: String },
    #[error(
        "{provider} does not support parameters: {}, for model={model}. To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n",
        loaded_repr(&json!(names))
    )]
    UnsupportedParams {
        provider: String,
        model: String,
        names: Vec<&'static str>,
    },
    #[error(
        "{provider} does not support parameters: {}, for model={model}, and dropping them leaves no {missing}",
        loaded_repr(&json!(names))
    )]
    NothingLeftAfterDrop {
        provider: String,
        model: String,
        names: Vec<&'static str>,
        missing: &'static str,
    },
    #[error("{provider} takes only {} images, got {}", allowed.join(", "), got.join(", "))]
    ImageTypes {
        provider: String,
        allowed: Vec<&'static str>,
        got: Vec<String>,
    },
    #[error(
        "{provider} takes image base64 only in the base64 alphabet, and {count} image(s) have other characters, such as a line break"
    )]
    ImageEncoding { provider: String, count: usize },
    #[error("{provider} takes at most {max} images per request, got {got}")]
    TooManyImages {
        provider: String,
        max: usize,
        got: usize,
    },
    #[error("{provider} takes images of at most {} each, got one of {} bytes", byte_limit(*max), grouped(*got))]
    ImageTooLarge {
        provider: String,
        max: usize,
        got: usize,
    },
    #[error("{provider} takes at most {} of images per request, got {} bytes", byte_limit(*max), grouped(*got))]
    ImagesTooLarge {
        provider: String,
        max: usize,
        got: usize,
    },
    #[error("Error: Unable to fetch image from URL. {fault}url={location}")]
    ImageFetch {
        fault: ImageFetchFault,
        /// The URL without the query a signed URL carries its signature in
        location: String,
        #[source]
        cause: Option<litellm_error::Source>,
    },
    #[error("Decisions provider '{provider}' cannot serve this request: {reason}")]
    CannotServe { provider: String, reason: String },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, thiserror::Error)]
pub enum ImageFetchFault {
    #[error(
        "The proxy could not resolve this host or its URL policy rejected it; an admin can check the proxy log and \
         `user_url_allowed_hosts` in litellm_settings. "
    )]
    Rejected,
    #[error("Status code: {0}, ")]
    Status(u16),
    #[default]
    #[error("")]
    Unread,
}

fn byte_limit(bytes: usize) -> String {
    format!(
        "{} bytes ({} MiB)",
        grouped(bytes),
        bytes as f64 / 1_048_576.0
    )
}

fn grouped(number: usize) -> String {
    let digits = number.to_string();
    let head = digits.len() % 3;
    let (first, rest) = digits.split_at(head);
    let groups = rest.as_bytes().chunks(3).map(String::from_utf8_lossy);
    (!first.is_empty())
        .then(|| first.into())
        .into_iter()
        .chain(groups)
        .collect::<Vec<_>>()
        .join(",")
}

/// A request that breaks the Decisions format's own rules
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RequestFault {
    /// A body that is not a request of the caller's format, as the route's types read it
    #[error("the body is not a request of its format")]
    Unreadable(#[source] litellm_error::Source),
    #[error("questions must name at least 1 question")]
    NoQuestions,
    #[error("questions can hold at most {max} questions")]
    TooManyQuestions { max: usize },
    #[error("questions: a question name cannot be empty")]
    EmptyQuestionName,
    #[error("questions.{name}: A noul question requires instructions or criteria")]
    NoulWithoutInstructions { name: String },
    #[error("questions.{name}: {field} must have between {min} and {max} entries, got {got}")]
    OptionCount {
        name: String,
        field: &'static str,
        min: usize,
        max: usize,
        got: usize,
    },
    #[error(
        "questions.{name}: Choice values must be unique, and a boolean cannot share its text with a string choice"
    )]
    DuplicateChoice { name: String },
    #[error("input: {role} messages only accept input text")]
    TextOnlyRole { role: &'static str },
    #[error(
        "{count} input_image part(s) have an image_url that is neither a data:image/...;base64, URL nor an http(s) URL"
    )]
    MalformedImages { count: usize },
    #[error(
        "assets: an asset reference must hold a non-space character and be at most {max} bytes"
    )]
    AssetReference { max: usize },
    #[error("assets.{reference}: data_base64 must be base64 bytes with no data: prefix")]
    AssetData { reference: String },
    #[error("{field} can hold at most {max} clips")]
    TooManyClips { field: &'static str, max: usize },
    #[error("{field}: each clip must be a {kind}/* base64 data URL or content_type and base64")]
    Clip {
        field: &'static str,
        kind: &'static str,
    },
    #[error(
        "documents: each must be an application/pdf base64 data URL, an http(s) URL, or content_type and base64"
    )]
    Document,
    #[error(
        "input_file requires exactly one of file_data, an application/pdf base64 data URL, or file_url, an http(s) URL"
    )]
    InputFile,
    #[error("extra_headers: {name} is not a valid header")]
    Header { name: String },
}
