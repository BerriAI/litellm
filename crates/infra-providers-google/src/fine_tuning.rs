//! Vertex AI supervised tuning (design §7.4.2 E-P5T22-6): `tuningJobs` over Gemini models. The
//! OpenAI training lines (`{"messages": [...]}`) become Vertex lines (`systemInstruction` and
//! `contents`) in the deployment's bucket. The tokens a finished job trained are the billable
//! tokens of the dataset the job reports times the epochs it ran, and a job whose figures are not
//! all reported stays unsettled.

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    Call, CancelAck, DeploymentView, FineTuningProvider, JobPoll, JobTerminal, ProviderFuture,
    ProviderJobRef, ResolvedCredentials, TrainingReport, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, chat, fine_tuning};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::batches::FILES;
use crate::gcs::{bucket_of, is_object, lines, uri};
use crate::vertex::{Publisher, VertexAdapter, parent_url, publisher_of, resource_url};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, malformed, refused};

const COLLECTION: &str = "tuningJobs";
const MODEL_PREFIX: &str = "gemini-";
const REF_SEPARATOR: char = '|';
const NO_EPOCHS: &str = "-";
const FT_IN: &str = "litellm/ft-in/";
const MAX_DISPLAY_NAME: usize = 128;
const AUTO: &str = "auto";

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

struct Hyper {
    epochs: Option<u64>,
    learning_rate: Option<f64>,
}

fn hyper_of(object: &Map<String, Value>) -> Result<Hyper, UpstreamError> {
    let mut hyper = Hyper {
        epochs: None,
        learning_rate: None,
    };
    for (name, value) in object {
        let auto = value.as_str() == Some(AUTO);
        match name.as_str() {
            "n_epochs" if auto => {}
            "n_epochs" => {
                hyper.epochs = Some(
                    value
                        .as_u64()
                        .filter(|epochs| *epochs > 0)
                        .ok_or_else(bad_request)?,
                );
            }
            "learning_rate_multiplier" if auto => {}
            "learning_rate_multiplier" => {
                hyper.learning_rate = Some(
                    value
                        .as_f64()
                        .filter(|rate| *rate > 0.0 && rate.is_finite())
                        .ok_or_else(bad_request)?,
                );
            }
            "batch_size" if auto => {}
            _ => return Err(bad_request()),
        }
    }
    Ok(hyper)
}

fn hyper_from(request: &fine_tuning::CreateRequest) -> Result<Hyper, UpstreamError> {
    match (&request.hyperparameters, &request.method) {
        (Some(_), Some(_)) => Err(bad_request()),
        (Some(Value::Object(legacy)), None) => hyper_of(legacy),
        (None, Some(Value::Object(method))) => {
            let kind = method.get("type").and_then(Value::as_str);
            let supervised = method.get("supervised").and_then(Value::as_object);
            if method
                .keys()
                .any(|key| key != "type" && key != "supervised")
                || kind.is_some_and(|kind| kind != "supervised")
            {
                return Err(bad_request());
            }
            let Some(supervised) = supervised else {
                return Ok(Hyper {
                    epochs: None,
                    learning_rate: None,
                });
            };
            if supervised.keys().any(|key| key != "hyperparameters") {
                return Err(bad_request());
            }
            match supervised.get("hyperparameters") {
                None => Ok(Hyper {
                    epochs: None,
                    learning_rate: None,
                }),
                Some(Value::Object(hyper)) => hyper_of(hyper),
                Some(_) => Err(bad_request()),
            }
        }
        (None, None) => Ok(Hyper {
            epochs: None,
            learning_rate: None,
        }),
        _ => Err(bad_request()),
    }
}

fn translate_training(raw: &[u8]) -> Result<Bytes, UpstreamError> {
    let mut out = Vec::new();
    for line in lines(raw) {
        let Value::Object(mut fields) = serde_json::from_slice(line).map_err(|_| bad_request())?
        else {
            return Err(bad_request());
        };
        let messages = fields.remove("messages").ok_or_else(bad_request)?;
        if !fields.is_empty() {
            return Err(bad_request());
        }
        let request: chat::Request =
            serde_json::from_value(json!({"model": "tuning", "messages": messages}))
                .map_err(|_| bad_request())?;
        let wire = crate::gemini::to_generate_content(&request)?;
        if wire
            .contents
            .last()
            .and_then(|content| content.role.as_deref())
            != Some("model")
        {
            return Err(bad_request());
        }
        let mut example = Map::new();
        if let Some(system) = wire.system_instruction {
            example.insert(
                "systemInstruction".to_owned(),
                serde_json::to_value(system).map_err(|_| refused(UpstreamErrorClass::Server))?,
            );
        }
        example.insert(
            "contents".to_owned(),
            serde_json::to_value(wire.contents).map_err(|_| refused(UpstreamErrorClass::Server))?,
        );
        serde_json::to_writer(&mut out, &Value::Object(example))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        out.push(b'\n');
    }
    if out.is_empty() {
        return Err(bad_request());
    }
    Ok(Bytes::from(out))
}

struct JobRef<'a> {
    epochs: Option<u64>,
    name: &'a str,
}

impl<'a> JobRef<'a> {
    fn parse(job: &'a ProviderJobRef) -> Result<JobRef<'a>, UpstreamError> {
        let corrupt = || refused(UpstreamErrorClass::Server);
        let (epochs, name) = job.expose().split_once(REF_SEPARATOR).ok_or_else(corrupt)?;
        let epochs = match epochs {
            NO_EPOCHS => None,
            digits => Some(digits.parse::<u64>().map_err(|_| corrupt())?),
        };
        Ok(JobRef { epochs, name })
    }
}

#[derive(Deserialize)]
struct Created {
    name: String,
}

#[derive(Deserialize)]
struct Wire {
    state: Option<String>,
    #[serde(rename = "baseModel")]
    base_model: Option<String>,
    #[serde(rename = "tunedModel")]
    tuned: Option<Tuned>,
    #[serde(rename = "startTime")]
    started: Option<String>,
    #[serde(rename = "tuningDataStats")]
    stats: Option<DataStats>,
    #[serde(rename = "supervisedTuningSpec")]
    spec: Option<Spec>,
}

#[derive(Deserialize)]
struct Tuned {
    model: Option<String>,
}

#[derive(Deserialize)]
struct DataStats {
    #[serde(rename = "supervisedTuningDataStats")]
    supervised: Option<Supervised>,
}

#[derive(Deserialize)]
struct Supervised {
    #[serde(rename = "totalBillableTokenCount")]
    billable: Option<Value>,
}

#[derive(Deserialize)]
struct Spec {
    #[serde(rename = "hyperParameters")]
    hyper: Option<SpecHyper>,
}

#[derive(Deserialize)]
struct SpecHyper {
    #[serde(rename = "epochCount")]
    epochs: Option<Value>,
}

fn count_of(value: &Value) -> Option<u64> {
    match value {
        Value::String(text) => text.parse().ok(),
        other => other.as_u64(),
    }
}

impl Wire {
    fn trained_tokens(&self, requested: Option<u64>) -> Option<u64> {
        let billable = self
            .stats
            .as_ref()?
            .supervised
            .as_ref()?
            .billable
            .as_ref()
            .and_then(count_of)?;
        let reported = self
            .spec
            .as_ref()
            .and_then(|spec| spec.hyper.as_ref())
            .and_then(|hyper| hyper.epochs.as_ref())
            .and_then(count_of);
        billable.checked_mul(reported.or(requested)?)
    }

    fn terminal(&self) -> Option<JobTerminal> {
        match self.state.as_deref()? {
            "JOB_STATE_SUCCEEDED" => Some(JobTerminal::Completed),
            "JOB_STATE_FAILED" => Some(JobTerminal::Failed),
            "JOB_STATE_CANCELLED" => Some(JobTerminal::Cancelled),
            "JOB_STATE_EXPIRED" => Some(JobTerminal::Expired),
            _ => None,
        }
    }

    fn literal(&self) -> &'static str {
        match self.state.as_deref() {
            Some("JOB_STATE_SUCCEEDED") => "succeeded",
            Some("JOB_STATE_FAILED" | "JOB_STATE_EXPIRED") => "failed",
            Some("JOB_STATE_CANCELLED") => "cancelled",
            Some("JOB_STATE_QUEUED" | "JOB_STATE_PENDING") => "queued",
            _ => "running",
        }
    }
}

fn status_of(job: &JobRef<'_>, wire: &Wire) -> fine_tuning::FineTuningJob {
    let completed = wire.terminal() == Some(JobTerminal::Completed);
    let tuned = wire
        .tuned
        .as_ref()
        .and_then(|tuned| tuned.model.clone())
        .filter(|_| completed);
    let trained = wire.trained_tokens(job.epochs).filter(|_| completed);
    fine_tuning::FineTuningJob {
        id: job.name.rsplit('/').next().unwrap_or(job.name).to_owned(),
        status: wire.literal().to_owned(),
        object: Some("fine_tuning.job".to_owned()),
        model: wire.base_model.clone(),
        training_file: None,
        validation_file: Nullable::Absent,
        fine_tuned_model: tuned.map_or(Nullable::Null, Nullable::Value),
        trained_tokens: trained.map_or(Nullable::Null, Nullable::Value),
        extra: Extra::default(),
    }
}

impl FineTuningProvider for VertexAdapter {
    fn submit<'a>(
        &'a self,
        call: Call<'a, fine_tuning::CreateRequest>,
    ) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(self.tuning_submit(call))
    }

    fn poll<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<fine_tuning::FineTuningJob>> {
        Box::pin(self.tuning_poll(d, c, job))
    }

    fn cancel<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(self.tuning_cancel(d, c, job))
    }

    fn finalize<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        job: &'a ProviderJobRef,
        _status: &'a fine_tuning::FineTuningJob,
    ) -> ProviderFuture<'a, TrainingReport> {
        Box::pin(self.tuning_finalize(d, c, job))
    }
}

impl VertexAdapter {
    async fn stage(
        &self,
        attempt: &Attempt<'_>,
        source: &str,
        object: &str,
    ) -> Result<(), UpstreamError> {
        let raw = self.get_object(attempt, source).await?;
        let translated = translate_training(&raw)?;
        self.put_object(attempt, object, translated).await?;
        Ok(())
    }

    async fn tuning_submit(
        &self,
        call: Call<'_, fine_tuning::CreateRequest>,
    ) -> Result<ProviderJobRef, UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if !model.starts_with(MODEL_PREFIX)
            || !crate::is_path_token(&model)
            || publisher_of(d) != Publisher::Google
        {
            return Err(bad_request());
        }
        let bucket = bucket_of(d)?;
        let attempt = Attempt::of(&call);
        let request = call.request;
        if request.seed.is_some()
            || request.integrations.is_some()
            || request.metadata.is_some()
            || !request.extra.is_empty()
            || request
                .suffix
                .as_ref()
                .is_some_and(|suffix| suffix.len() > MAX_DISPLAY_NAME)
        {
            return Err(bad_request());
        }
        let hyper = hyper_from(&request)?;
        let sources = std::iter::once(request.training_file.as_str())
            .chain(request.validation_file.as_deref());
        if !sources
            .into_iter()
            .all(|file| file.starts_with(FILES) && is_object(file))
        {
            return Err(bad_request());
        }
        let id = self.sender.deps.ids.ulid().to_string().to_lowercase();
        let training = format!("{FT_IN}{id}-training.jsonl");
        let validation = format!("{FT_IN}{id}-validation.jsonl");
        self.stage(&attempt, &request.training_file, &training)
            .await?;
        let mut staged = vec![training.as_str()];
        if let Some(file) = &request.validation_file {
            if let Err(error) = self.stage(&attempt, file, &validation).await {
                self.discard(&attempt, &staged).await;
                return Err(error);
            }
            staged.push(validation.as_str());
        }
        let mut spec = Map::new();
        spec.insert(
            "trainingDatasetUri".to_owned(),
            Value::String(uri(bucket, &training)),
        );
        if request.validation_file.is_some() {
            spec.insert(
                "validationDatasetUri".to_owned(),
                Value::String(uri(bucket, &validation)),
            );
        }
        let mut parameters = Map::new();
        if let Some(epochs) = hyper.epochs {
            parameters.insert("epochCount".to_owned(), json!(epochs));
        }
        if let Some(rate) = hyper.learning_rate {
            parameters.insert("learningRateMultiplier".to_owned(), json!(rate));
        }
        if !parameters.is_empty() {
            spec.insert("hyperParameters".to_owned(), Value::Object(parameters));
        }
        let mut body = Map::new();
        body.insert("baseModel".to_owned(), Value::String(model));
        body.insert("supervisedTuningSpec".to_owned(), Value::Object(spec));
        if let Some(suffix) = request.suffix.filter(|suffix| !suffix.is_empty()) {
            body.insert("tunedModelDisplayName".to_owned(), Value::String(suffix));
        }
        match self.create_tuning_job(&attempt, &Value::Object(body)).await {
            Ok(name) => {
                let epochs = hyper
                    .epochs
                    .map_or_else(|| NO_EPOCHS.to_owned(), |epochs| epochs.to_string());
                Ok(ProviderJobRef::new(format!(
                    "{epochs}{REF_SEPARATOR}{name}"
                )))
            }
            Err(error) => {
                self.discard(&attempt, &staged).await;
                Err(error)
            }
        }
    }

    async fn create_tuning_job(
        &self,
        attempt: &Attempt<'_>,
        body: &Value,
    ) -> Result<String, UpstreamError> {
        let d = attempt.deployment;
        let url = parent_url(d, COLLECTION)?;
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(attempt, &url, Bytes::from(bytes), JSON)?;
        let bytes = self
            .sender
            .exchange(out, attempt, MAX_RESPONSE_BYTES)
            .await?;
        let created: Created = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        resource_url(d, &created.name, COLLECTION, None).map_err(|_| malformed())?;
        Ok(created.name)
    }

    async fn fetch_tuning_job(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &JobRef<'_>,
    ) -> Result<Wire, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let url = resource_url(d, job.name, COLLECTION, None)?;
        let out = self
            .sender
            .request(&attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }

    async fn tuning_poll(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<JobPoll<fine_tuning::FineTuningJob>, UpstreamError> {
        self.pinned(d.base_url)?;
        let job = JobRef::parse(job)?;
        let wire = match self.fetch_tuning_job(d, credentials, &job).await {
            Ok(wire) => wire,
            Err(error) if error.status == Some(404) => return Ok(JobPoll::NotFound),
            Err(error) => return Err(error),
        };
        if wire.state.is_none() {
            return Err(malformed());
        }
        let status = status_of(&job, &wire);
        Ok(match wire.terminal() {
            Some(terminal) => JobPoll::Terminal(status, terminal),
            None => JobPoll::Running(status),
        })
    }

    async fn tuning_cancel(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<CancelAck, UpstreamError> {
        self.pinned(d.base_url)?;
        let job = JobRef::parse(job)?;
        let attempt = Attempt::bare(d, credentials);
        let url = resource_url(d, job.name, COLLECTION, Some("cancel"))?;
        let out = self
            .sender
            .post(&attempt, &url, Bytes::from_static(b"{}"), JSON)?;
        match self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await
        {
            Ok(_) => Ok(CancelAck::Accepted),
            Err(error) if matches!(error.status, Some(400 | 409)) => Ok(CancelAck::AlreadyTerminal),
            Err(error) => Err(error),
        }
    }

    async fn tuning_finalize(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        job: &ProviderJobRef,
    ) -> Result<TrainingReport, UpstreamError> {
        self.pinned(d.base_url)?;
        let job = JobRef::parse(job)?;
        let wire = self.fetch_tuning_job(d, credentials, &job).await?;
        Ok(match wire.terminal() {
            Some(JobTerminal::Completed) => wire
                .trained_tokens(job.epochs)
                .map_or(TrainingReport::Unreported, TrainingReport::Tokens),
            Some(_) if wire.started.is_none() => TrainingReport::NotStarted,
            _ => TrainingReport::Unreported,
        })
    }
}
