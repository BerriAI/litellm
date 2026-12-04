//! What the media call families share (design §8.18.2, §8.18.3 A table): the reading of a
//! multipart request into a staged one, the gate every JSON body of the families passes, and the
//! check that a model group has a deployment that serves the endpoint at all.

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use http::HeaderMap;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_ports::media::{Staged, StagedFile};
use litellm_ports::provider::{Call, DeploymentView, ProviderId, Upload};
use litellm_ports::upload::{FilePart, TEXT_FIELDS_BYTES, TextFields, UploadError, UploadParser};
use litellm_protocol::{audio, images};
use rust_decimal::Decimal;
use serde::Serialize;
use serde_json::{Map, Number, Value};

use super::media_gate::pointer_free_strict;
use super::{CallEndpoint, PipelineServices, Prepared, pipeline::deployment_url};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::{DeploymentNeeds, group_deployments};
use crate::uploads::{BodyLimits, BodyStream, FileCheck, UploadRoute};

/// Implements the members of a [`CallEndpoint`] that only a streaming endpoint has, for one whose
/// call never streams.
macro_rules! never_streams {
    ($req:ty) => {
        fn stream(_: &$req) -> bool {
            false
        }

        fn kind(chunk: &$crate::inference::Never) -> litellm_domain::router::commit::EventKind {
            match *chunk {}
        }

        fn event_name(chunk: &$crate::inference::Never) -> Option<String> {
            match *chunk {}
        }

        fn generated_text(chunk: &$crate::inference::Never, _: &mut String) {
            match *chunk {}
        }

        fn observed_input(chunk: &$crate::inference::Never) -> Option<u64> {
            match *chunk {}
        }

        fn requested_usage(_: &$req) -> bool {
            false
        }

        fn inject_usage(_: &mut $req) {}

        fn strip_usage(chunk: $crate::inference::Never) -> Option<$crate::inference::Never> {
            match chunk {}
        }

        fn mock_chunks(
            _: &str,
            _: &litellm_domain::controls::MockControls,
            _: &str,
            _: u64,
        ) -> Result<Vec<$crate::inference::Never>, serde_json::Error> {
            Ok(Vec::new())
        }
    };
}

pub(crate) use never_streams;

/// The members of a [`CallEndpoint`] that name an output cap, for a call that generates no
/// capped output.
macro_rules! no_output_cap {
    ($req:ty) => {
        fn max_tokens(_: &$req) -> Option<u64> {
            None
        }

        fn output_cap_param(_: &$req) -> &'static str {
            "max_tokens"
        }

        fn set_output_cap(_: &mut $req, _: u64, _: &str) {}
    };
}

pub(crate) use no_output_cap;

pub(crate) fn unreadable() -> String {
    "the request cannot be read".to_owned()
}

/// The end-user identities of a request whose body carries only a `user`.
pub(crate) fn user_identities(
    user: Option<&String>,
) -> litellm_domain::admission::end_user::RequestIdentities {
    litellm_domain::admission::end_user::RequestIdentities {
        header: None,
        body_user: user.cloned(),
        anthropic_user_id: None,
        safety_identifier: None,
    }
}

/// Why `request` may not go to an upstream that carries the gateway's credentials: any field
/// that is not prose for the model names, or holds, a reference to something the upstream would
/// fetch or look up with the gateway's account. `prose` are the fields whose text the upstream
/// only reads; they are left out of the walk, every other value is looked at, whatever its key.
pub(crate) fn refuse_references<T: Serialize>(request: &T, prose: &[&str]) -> Result<(), String> {
    let Value::Object(mut fields) = serde_json::to_value(request).map_err(|_| unreadable())? else {
        return Err(unreadable());
    };
    prose.iter().for_each(|key| {
        fields.remove(*key);
    });
    pointer_free_strict(&Value::Object(fields))
}

/// The `Prepared` of a media call: unchanged but for the endpoint family the catalog must agree
/// with, after the check that some deployment of the group serves the endpoint.
pub(crate) fn prepare_media<'a, E: CallEndpoint, A: ApiAuthentication + 'static>(
    svc: &'a PipelineServices<A>,
    principal: &'a Principal,
    group: ModelGroupId,
    req: E::Req,
    family: EndpointFamily,
) -> BoxFuture<'a, Result<Prepared<E::Req>, AppError>> {
    let served = ensure_served::<E, A>(svc, principal, group);
    Box::pin(std::future::ready(served.map(|()| Prepared {
        needs: DeploymentNeeds {
            family: Some(family),
            ..DeploymentNeeds::default()
        },
        ..Prepared::unchanged(req)
    })))
}

/// `Ok` unless the group has deployments and none of them serves `E` natively. These endpoints
/// are never bridged (§7.5.4), so a group of chat models is answered with a client error rather
/// than a routing failure.
fn ensure_served<E: CallEndpoint, A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    principal: &Principal,
    group: ModelGroupId,
) -> Result<(), AppError> {
    let snapshot = svc.snapshot.load();
    let rows = group_deployments(&snapshot, principal, group);
    let serves = |row: &litellm_ports::config::DeploymentRow| -> bool {
        let Some(ports) = svc.providers.get(&ProviderId(row.provider.clone())) else {
            return false;
        };
        let Some(base) = deployment_url(row) else {
            return false;
        };
        let view = DeploymentView {
            row,
            captured_model: None,
            base_url: &base,
            provider_params: &row.params.provider,
            flags: None,
        };
        ports
            .provider()
            .capabilities(&view)
            .native
            .contains(E::PROTOCOL)
    };
    if rows.is_empty() || rows.iter().any(serves) {
        return Ok(());
    }
    Err(AppError::InvalidRequest {
        reason: "the model does not serve this endpoint".to_owned(),
    })
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// How the text fields of a form become the JSON the protocol type reads.
struct FieldTypes {
    integers: &'static [&'static str],
    floats: &'static [&'static str],
    booleans: &'static [&'static str],
}

const IMAGE_FIELDS: FieldTypes = FieldTypes {
    integers: &["n"],
    floats: &[],
    booleans: &[],
};

const TRANSCRIPTION_FIELDS: FieldTypes = FieldTypes {
    integers: &[],
    floats: &["temperature"],
    booleans: &["stream"],
};

const TRANSLATION_FIELDS: FieldTypes = FieldTypes {
    integers: &[],
    floats: &["temperature"],
    booleans: &[],
};

fn typed_value(key: &str, value: &str, types: &FieldTypes) -> Result<Value, AppError> {
    if types.integers.contains(&key) {
        return value
            .parse::<u64>()
            .map(Value::from)
            .map_err(|_| invalid("a numeric form field is not a whole number"));
    }
    if types.floats.contains(&key) {
        return value
            .parse::<f64>()
            .ok()
            .and_then(Number::from_f64)
            .map(Value::Number)
            .ok_or_else(|| invalid("a numeric form field is not a number"));
    }
    if types.booleans.contains(&key) {
        return match value {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(invalid("a boolean form field is neither true nor false")),
        };
    }
    Ok(Value::String(value.to_owned()))
}

/// The text fields of a form as one JSON object: a name repeated is refused (the first and the
/// last of two equal names would be two different requests), except the `name[]` lists, whose
/// values are collected. A `model` the path names is added, or must agree with the form's.
fn fields_of(
    text: &TextFields,
    types: &FieldTypes,
    path_model: Option<&str>,
) -> Result<Map<String, Value>, AppError> {
    let mut fields = Map::new();
    for field in &text.0 {
        let (key, list) = field
            .name
            .strip_suffix("[]")
            .map_or((field.name.as_str(), false), |key| (key, true));
        let value = typed_value(key, &field.value, types)?;
        if list {
            match fields
                .entry(key.to_owned())
                .or_insert_with(|| Value::Array(Vec::new()))
            {
                Value::Array(items) => items.push(value),
                _ => return Err(invalid("a form field is both a list and a single value")),
            }
        } else if fields.insert(key.to_owned(), value).is_some() {
            return Err(invalid("the form repeats a field"));
        }
    }
    let Some(named) = path_model else {
        return Ok(fields);
    };
    match fields.get("model") {
        Some(Value::String(model)) if model == named => {}
        Some(_) => return Err(invalid("`model` in the form differs from the request path")),
        None => {
            fields.insert("model".to_owned(), Value::String(named.to_owned()));
        }
    }
    Ok(fields)
}

fn schema<T: serde::de::DeserializeOwned>(fields: Map<String, Value>) -> Result<T, AppError> {
    serde_json::from_value(Value::Object(fields))
        .map_err(|_| invalid("the form fields do not match the endpoint's schema"))
}

/// The most of a file read in one piece for the type check.
const SNIFF_WINDOW: usize = 4096;

/// One file read whole under the route's limits and judged by its name, declared type and first
/// bytes.
pub(crate) struct Received {
    pub(crate) name: String,
    pub(crate) check: FileCheck,
    pub(crate) data: Bytes,
}

pub(crate) async fn read_whole(
    part: FilePart,
    check: FileCheck,
    file_limit: u64,
    total: &mut u64,
    total_limit: u64,
) -> Result<Received, AppError> {
    let FilePart { name, body, .. } = part;
    let mut body = body;
    let mut data = BytesMut::new();
    while let Some(chunk) = body.next().await {
        let chunk = chunk?;
        let len = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
        *total = total.saturating_add(len);
        let read = u64::try_from(data.len())
            .unwrap_or(u64::MAX)
            .saturating_add(len);
        if read > file_limit || *total > total_limit {
            return Err(UploadError::TooLarge {
                limit_bytes: if read > file_limit {
                    file_limit
                } else {
                    total_limit
                },
            }
            .into());
        }
        data.extend_from_slice(&chunk);
    }
    if data.is_empty() {
        return Err(invalid("an uploaded file is empty"));
    }
    check.sniff(data.get(..SNIFF_WINDOW.min(data.len())).unwrap_or_default())?;
    Ok(Received {
        name,
        check,
        data: data.freeze(),
    })
}

/// What the header of a file declares: its duration (audio) or its pixel size (image).
type HeaderFacts = (Option<Decimal>, Option<(u32, u32)>);

type Facts = fn(&str, &[u8]) -> Result<HeaderFacts, AppError>;

fn audio_facts(extension: &str, data: &[u8]) -> Result<HeaderFacts, AppError> {
    Ok((super::audio::container_duration(extension, data), None))
}

fn image_facts(extension: &str, data: &[u8]) -> Result<HeaderFacts, AppError> {
    let dimensions = super::images::dimensions(extension, data)
        .ok_or_else(|| invalid("an image header cannot be read"))?;
    Ok((None, Some(dimensions)))
}

/// What one multipart route takes: its form fields, the file fields of which at least one must
/// be present, how many files it takes at most, and what the header of a file declares.
struct Spec {
    route: UploadRoute,
    types: FieldTypes,
    any_of: &'static [&'static str],
    max_files: usize,
    facts: Facts,
}

const IMAGE_EDIT: Spec = Spec {
    route: UploadRoute::ImageEdit,
    types: IMAGE_FIELDS,
    any_of: &["image", "image[]"],
    max_files: 17,
    facts: image_facts,
};

const IMAGE_VARIATION: Spec = Spec {
    route: UploadRoute::ImageVariation,
    types: IMAGE_FIELDS,
    any_of: &["image"],
    max_files: 1,
    facts: image_facts,
};

const TRANSCRIPTION: Spec = Spec {
    route: UploadRoute::AudioTranscription,
    types: TRANSCRIPTION_FIELDS,
    any_of: &["file"],
    max_files: 1,
    facts: audio_facts,
};

const TRANSLATION: Spec = Spec {
    route: UploadRoute::AudioTranslation,
    types: TRANSLATION_FIELDS,
    any_of: &["file"],
    max_files: 1,
    facts: audio_facts,
};

/// Reads multipart requests into staged ones. The parser and the limits are injected; every
/// bound is enforced on the bytes as they arrive and again on the staged file.
pub struct MediaUploads {
    parser: Arc<dyn UploadParser>,
    limits: BodyLimits,
}

impl MediaUploads {
    pub fn new(parser: Arc<dyn UploadParser>, limits: BodyLimits) -> MediaUploads {
        MediaUploads { parser, limits }
    }

    async fn stage(
        &self,
        spec: &Spec,
        headers: &HeaderMap,
        body: BodyStream,
        path_model: Option<&str>,
    ) -> Result<(Map<String, Value>, Vec<StagedFile>), AppError> {
        let cap = self.limits.resolve(spec.route, None);
        let mut source = self
            .parser
            .parse(headers, body, self.limits.upload_limits(spec.route, None))
            .await?;
        let text = source.next_text_fields(TEXT_FIELDS_BYTES).await?;
        let fields = fields_of(&text, &spec.types, path_model)?;
        let mut files = Vec::new();
        let mut total = 0u64;
        while let Some(part) = source.next_file_part().await? {
            if files.len() >= spec.max_files {
                return Err(UploadError::TooManyFiles {
                    limit: spec.max_files,
                }
                .into());
            }
            let check = FileCheck::of(
                spec.route,
                part.filename.as_deref(),
                part.content_type.as_deref(),
            )?;
            let received = read_whole(
                part,
                check,
                cap.file_bytes,
                &mut total,
                cap.total_file_bytes,
            )
            .await?;
            let (duration_seconds, dimensions) =
                (spec.facts)(received.check.extension(), &received.data)?;
            files.push(StagedFile {
                field: received.name,
                filename: Some(received.check.filename.as_str().to_owned()),
                content_type: Some(received.check.content_type),
                data: received.data,
                duration_seconds,
                dimensions,
            });
        }
        if !files
            .iter()
            .any(|file| spec.any_of.contains(&file.field.as_str()))
        {
            return Err(invalid("the upload has no file to work on"));
        }
        Ok((fields, files))
    }

    pub async fn image_edit(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
        path_model: Option<&str>,
    ) -> Result<Staged<images::EditRequest>, AppError> {
        let (fields, files) = self.stage(&IMAGE_EDIT, headers, body, path_model).await?;
        if files.iter().filter(|file| file.field == "mask").count() > 1 {
            return Err(invalid("the upload has more than one mask"));
        }
        Ok(Staged {
            fields: schema(fields)?,
            files,
        })
    }

    pub async fn image_variation(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
        path_model: Option<&str>,
    ) -> Result<Staged<images::VariationRequest>, AppError> {
        let (fields, files) = self
            .stage(&IMAGE_VARIATION, headers, body, path_model)
            .await?;
        Ok(Staged {
            fields: schema(fields)?,
            files,
        })
    }

    pub async fn transcription(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
        path_model: Option<&str>,
    ) -> Result<Staged<audio::TranscriptionRequest>, AppError> {
        let (fields, files) = self
            .stage(&TRANSCRIPTION, headers, body, path_model)
            .await?;
        Ok(Staged {
            fields: schema(fields)?,
            files,
        })
    }

    pub async fn translation(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
        path_model: Option<&str>,
    ) -> Result<Staged<audio::TranslationRequest>, AppError> {
        let (fields, files) = self.stage(&TRANSLATION, headers, body, path_model).await?;
        Ok(Staged {
            fields: schema(fields)?,
            files,
        })
    }
}

/// The call as an adapter takes a multipart request: the staged files as upload parts.
pub(super) fn upload_call<'a, F>(call: Call<'a, Staged<F>>) -> Call<'a, Upload<F>> {
    Call {
        request: call.request.into_upload(),
        deployment: call.deployment,
        credentials: call.credentials,
        timeouts: call.timeouts,
        request_budget: call.request_budget,
        cancel: call.cancel,
        span: call.span,
        attempt_index: call.attempt_index,
        session_id: call.session_id,
        client_headers: call.client_headers,
    }
}

/// Whether the usage an upstream reported names nothing the call can be priced by, so that the
/// endpoint settles on what the request and the response themselves say (basis E).
pub(crate) fn unmetered(usage: &litellm_domain::usage::Usage) -> bool {
    usage.service.is_empty()
        && usage.prompt_total().is_ok_and(|total| total == 0)
        && usage.output_text == 0
        && usage.output_reasoning == 0
        && usage.audio_out == 0
        && usage.image_out == 0
}
