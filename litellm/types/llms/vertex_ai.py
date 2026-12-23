from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Final, Literal, Protocol

from pydantic import JsonValue
from typing_extensions import (
    NotRequired,
    ReadOnly,
    Required,
    TypedDict,
)

from litellm.types.llms.openai import (
    ChatCompletionFileObject,
    EmbeddingInput,
    ImageURLListItem,
    OpenAIChatCompletionTextObject,
)
from litellm.types.token_count import TokenCountSourceFields

# Gemini supports nested-list inputs (e.g. [["text", "image"]]) as an explicit
# opt-in for combined embeddings — a provider-specific extension of the
# OpenAI-faithful EmbeddingInput shape.
GeminiEmbeddingElement = str | ChatCompletionFileObject | OpenAIChatCompletionTextObject
GeminiEmbeddingInput = (
    EmbeddingInput | list[GeminiEmbeddingElement] | list[list[str]] | list[list[GeminiEmbeddingElement]]
)


class GeminiImageProviderSpecificFields(TypedDict, total=False):
    thought_signature: ReadOnly[str]


class GeminiImageURLListItem(ImageURLListItem):
    provider_specific_fields: ReadOnly[GeminiImageProviderSpecificFields]


class FunctionResponse(TypedDict, total=False):
    # `id` correlates this response with the originating `functionCall` part.
    # Supported on Gemini 3+; older Gemini models reject this field.
    id: str
    name: Required[str]
    response: dict | None
    parts: list["FunctionResponsePartType"]


class FunctionCall(TypedDict, total=False):
    # `id` correlates the corresponding `functionResponse` on Gemini 3+.
    # Older Gemini models omit/reject this field.
    id: str
    name: Required[str]
    args: dict | None


class FileDataType(TypedDict):
    mime_type: str
    file_uri: str  # the cloud storage uri of storing this file


class BlobType(TypedDict, total=False):
    mime_type: Required[str]
    data: Required[str]


class GeminiFileInspectionMetadata(TypedDict, total=False):
    document_metadata: ReadOnly[Mapping[str, object]]
    spreadsheet_metadata: ReadOnly[Mapping[str, object]]
    audio_metadata: ReadOnly[Mapping[str, object]]
    media_resolution: ReadOnly[Mapping[str, str]]


class VideoMetadataType(TypedDict, total=False):
    fps: ReadOnly[float]
    startOffset: ReadOnly[str]
    endOffset: ReadOnly[str]
    contentLayers: ReadOnly[Sequence[str]]


class FunctionResponsePartType(GeminiFileInspectionMetadata, total=False):
    inline_data: BlobType
    file_data: FileDataType
    video_metadata: ReadOnly[VideoMetadataType]


class SpeechMetadataType(TypedDict, total=False):
    style: ReadOnly[str]
    speaker: ReadOnly[str]


class PartType(GeminiFileInspectionMetadata, total=False):
    text: str
    speechMetadata: ReadOnly[SpeechMetadataType]
    inline_data: BlobType
    file_data: FileDataType
    function_call: FunctionCall
    function_response: FunctionResponse
    thought: bool
    thoughtSignature: str
    video_metadata: ReadOnly[VideoMetadataType]
    media_processing: ReadOnly[str]


class HttpxFunctionCall(TypedDict, total=False):
    # `id` correlates the corresponding `functionResponse` on Gemini 3+.
    # Older Gemini models omit/reject this field.
    id: str
    name: Required[str]
    args: dict


class HttpxExecutableCode(TypedDict):
    code: str
    language: str


class HttpxCodeExecutionResult(TypedDict):
    outcome: str
    output: str


class HttpxBlobType(TypedDict, total=False):
    mimeType: str
    data: str


class HttpxServerSideToolCall(TypedDict, total=False):
    toolType: str
    id: str
    args: dict


class HttpxServerSideToolResponse(TypedDict, total=False):
    toolType: str
    id: str
    response: str | dict


class HttpxPartType(TypedDict, total=False):
    text: str
    inlineData: HttpxBlobType
    fileData: FileDataType
    functionCall: HttpxFunctionCall
    functionResponse: FunctionResponse
    toolCall: HttpxServerSideToolCall
    toolResponse: HttpxServerSideToolResponse
    executableCode: HttpxExecutableCode
    codeExecutionResult: HttpxCodeExecutionResult
    thought: bool
    thoughtSignature: str
    mediaResolution: Literal["low", "medium", "high"]


class HttpxContentType(TypedDict, total=False):
    role: Literal["user", "model"]
    parts: list[HttpxPartType]


class ContentType(TypedDict, total=False):
    role: Literal["user", "model"]
    parts: Required[list[PartType]]


class SystemInstructions(TypedDict):
    parts: Required[list[PartType]]


class Schema(TypedDict, total=False):
    type: Literal["STRING", "INTEGER", "BOOLEAN", "NUMBER", "ARRAY", "OBJECT"]
    format: Literal["enum", "date-time"]
    title: str
    description: str
    nullable: bool
    default: ReadOnly[object]
    items: "Schema"
    minItems: str
    maxItems: str
    enum: list[str]
    properties: dict[str, "Schema"]
    propertyOrdering: list[str]
    required: list[str]
    minProperties: str
    maxProperties: str
    minimum: float
    maximum: float
    minLength: str
    maxLength: str
    pattern: str
    example: ReadOnly[object]
    anyOf: list["Schema"]


class FunctionDeclaration(TypedDict, total=False):
    name: Required[str]
    description: str
    parameters: Schema | dict
    parametersJsonSchema: ReadOnly[Mapping[str, JsonValue]]
    response: Schema


class VertexAISearch(TypedDict, total=False):
    datastore: Required[str]


class Retrieval(TypedDict):
    source: VertexAISearch


class FunctionCallingConfig(TypedDict, total=False):
    mode: ReadOnly[Literal["ANY", "AUTO", "NONE", "VALIDATED"]]
    allowed_function_names: list[str]


HarmCategory = Literal[
    "HARM_CATEGORY_UNSPECIFIED",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
]
HarmBlockThreshold = Literal[
    "HARM_BLOCK_THRESHOLD_UNSPECIFIED",
    "BLOCK_LOW_AND_ABOVE",
    "BLOCK_MEDIUM_AND_ABOVE",
    "BLOCK_ONLY_HIGH",
    "BLOCK_NONE",
]
HarmBlockMethod = Literal["HARM_BLOCK_METHOD_UNSPECIFIED", "SEVERITY", "PROBABILITY"]

HarmProbability = Literal["HARM_PROBABILITY_UNSPECIFIED", "NEGLIGIBLE", "LOW", "MEDIUM", "HIGH"]

HarmSeverity = Literal[
    "HARM_SEVERITY_UNSPECIFIED",
    "HARM_SEVERITY_NEGLIGIBLE",
    "HARM_SEVERITY_LOW",
    "HARM_SEVERITY_MEDIUM",
    "HARM_SEVERITY_HIGH",
]


class SafetSettingsConfig(TypedDict, total=False):
    category: HarmCategory
    threshold: HarmBlockThreshold
    max_influential_terms: int
    method: HarmBlockMethod


class GeminiThinkingConfig(TypedDict, total=False):
    includeThoughts: bool
    thinkingBudget: int
    thinkingLevel: ReadOnly[Literal["minimal", "low", "medium", "high", "xhigh", "max"]]


GeminiResponseModalities = Literal["TEXT", "IMAGE", "AUDIO", "VIDEO"]

GeminiImageAspectRatio = Literal["1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9"]

GeminiImageSize = Literal["1K", "2K", "4K", "8K"]


class GeminiImageConfig(TypedDict, total=False):
    aspectRatio: GeminiImageAspectRatio
    imageSize: GeminiImageSize


class PrebuiltVoiceConfig(TypedDict):
    voiceName: str


class VoiceConfig(TypedDict):
    prebuiltVoiceConfig: PrebuiltVoiceConfig


class SpeakerVoiceConfig(TypedDict):
    speaker: ReadOnly[str]
    voiceConfig: ReadOnly[VoiceConfig]


class MultiSpeakerVoiceConfig(TypedDict):
    speakerVoiceConfigs: ReadOnly[Sequence[SpeakerVoiceConfig]]


class SpeechConfig(TypedDict, total=False):
    voiceConfig: VoiceConfig
    multiSpeakerVoiceConfig: ReadOnly[MultiSpeakerVoiceConfig]
    languageCode: str


class TranslationConfig(TypedDict, total=False):
    targetLanguageCode: ReadOnly[str]
    echoTargetLanguage: ReadOnly[bool]


class GenerationConfig(TypedDict, total=False):
    temperature: float
    top_p: float
    top_k: float
    candidate_count: int
    max_output_tokens: int
    stop_sequences: list[str]
    presence_penalty: float
    frequency_penalty: float
    response_mime_type: Literal["text/plain", "application/json"]
    response_schema: dict
    response_json_schema: dict
    responseFormat: dict
    seed: int
    responseLogprobs: bool
    logprobs: int
    responseModalities: list[GeminiResponseModalities]
    imageConfig: GeminiImageConfig
    thinkingConfig: GeminiThinkingConfig
    mediaResolution: str
    speechConfig: SpeechConfig


class VertexToolName(str, Enum):
    """Enum for Vertex AI tool field names."""

    GOOGLE_SEARCH = "googleSearch"
    GOOGLE_SEARCH_RETRIEVAL = "googleSearchRetrieval"
    ENTERPRISE_WEB_SEARCH = "enterpriseWebSearch"
    URL_CONTEXT = "url_context"
    CODE_EXECUTION = "code_execution"
    GOOGLE_MAPS = "googleMaps"
    COMPUTER_USE = "computerUse"


class Tools(TypedDict, total=False):
    function_declarations: list[FunctionDeclaration]
    googleSearch: dict
    googleSearchRetrieval: dict
    enterpriseWebSearch: dict
    url_context: dict
    code_execution: dict
    googleMaps: dict
    computerUse: dict
    retrieval: Retrieval


class ToolConfig(TypedDict, total=False):
    functionCallingConfig: FunctionCallingConfig
    includeServerSideToolInvocations: bool


class TTL(TypedDict, total=False):
    seconds: Required[float]
    nano: float


class PromptTokensDetails(TypedDict):
    modality: ReadOnly[str]
    tokenCount: ReadOnly[int]


class UsageMetadata(TypedDict, total=False):
    promptTokenCount: int
    totalTokenCount: int
    candidatesTokenCount: int
    responseTokenCount: int
    cachedContentTokenCount: int
    toolUsePromptTokenCount: int
    toolUsePromptTokensDetails: list[PromptTokensDetails]
    promptTokensDetails: list[PromptTokensDetails]
    cacheTokensDetails: list[PromptTokensDetails]
    thoughtsTokenCount: int
    responseTokensDetails: list[PromptTokensDetails]
    candidatesTokensDetails: list[PromptTokensDetails]  # Alternative key name used in some responses


USAGE_METADATA_TOKEN_COUNT_KEYS: Final = frozenset(
    {
        "promptTokenCount",
        "totalTokenCount",
        "candidatesTokenCount",
        "responseTokenCount",
        "cachedContentTokenCount",
        "toolUsePromptTokenCount",
        "thoughtsTokenCount",
    }
)


class TokenCountDetailsResponse(TokenCountSourceFields):
    """
    Response structure for token count details with modality breakdown.

    Example:
        {'totalTokens': 12, 'promptTokensDetails': [{'modality': 'TEXT', 'tokenCount': 12}],
         'litellm_count_source': 'provider'}
    """

    totalTokens: int
    promptTokensDetails: list[PromptTokensDetails]


class CachedContent(TypedDict, total=False):
    ttl: TTL
    expire_time: str
    contents: list[ContentType]
    tools: list[Tools]
    createTime: str  # "2014-10-02T15:01:23Z" and "2014-10-02T15:01:23.045123456Z"
    updateTime: str  # "2014-10-02T15:01:23Z" and "2014-10-02T15:01:23.045123456Z"
    usageMetadata: UsageMetadata
    expireTime: str  # "2014-10-02T15:01:23Z" and "2014-10-02T15:01:23.045123456Z"
    name: str
    displayName: str
    model: str
    systemInstruction: ContentType
    toolConfig: ToolConfig


class RequestBody(TypedDict, total=False):
    contents: Required[list[ContentType]]
    system_instruction: SystemInstructions
    tools: Tools
    toolConfig: ToolConfig
    safetySettings: list[SafetSettingsConfig]
    generationConfig: GenerationConfig
    cachedContent: str
    labels: dict[str, str]
    serviceTier: str
    continuationToken: str  # writable-ok: transform_request_body fills the body field by field


class CachedContentRequestBody(TypedDict, total=False):
    contents: Required[list[ContentType]]
    system_instruction: SystemInstructions
    tools: Tools | None
    toolConfig: ToolConfig
    model: Required[str]  # Format: models/{model}
    ttl: str  # ending in 's' - Example: "3.5s".
    displayName: str


class CachedContentListAllResponseBody(TypedDict, total=False):
    cachedContents: list[CachedContent]
    nextPageToken: str


class SafetyRatings(TypedDict):
    category: HarmCategory
    probability: HarmProbability
    probabilityScore: int
    severity: HarmSeverity
    blocked: bool


class Date(TypedDict):
    year: int
    month: int
    date: int


class Citation(TypedDict):
    startIndex: int
    endIndex: int
    uri: str
    title: str
    license: str
    publicationDate: Date


class CitationMetadata(TypedDict, total=False):
    citations: ReadOnly[Sequence[Citation]]
    citationSources: ReadOnly[Sequence[Citation]]


class SearchEntryPoint(TypedDict, total=False):
    renderedContent: str
    sdkBlob: str


class GroundingSegment(TypedDict, total=False):
    partIndex: ReadOnly[int]
    startIndex: ReadOnly[int]
    endIndex: ReadOnly[int]
    text: ReadOnly[str]


class GroundingSupport(TypedDict, total=False):
    segment: ReadOnly[GroundingSegment]
    groundingChunkIndices: ReadOnly[Sequence[int]]
    confidenceScores: ReadOnly[Sequence[float]]


class GroundingMetadata(TypedDict, total=False):
    webSearchQueries: list[str]
    searchEntryPoint: SearchEntryPoint
    groundingAttributions: list[dict]
    groundingSupports: ReadOnly[Sequence[GroundingSupport]]


class LogprobsCandidate(TypedDict):
    token: str
    tokenId: int
    logProbability: float


class LogprobsTopCandidate(TypedDict):
    candidates: list[LogprobsCandidate]


class LogprobsResult(TypedDict, total=False):
    topCandidates: list[LogprobsTopCandidate]
    chosenCandidates: list[LogprobsCandidate]


class UrlMetadata(TypedDict, total=False):
    retrievedUrl: str
    urlRetrievalStatus: str


class UrlContextMetadata(TypedDict, total=False):
    urlMetadata: list[UrlMetadata]


GeminiFinishReason = Literal[
    "FINISH_REASON_UNSPECIFIED",
    "STOP",
    "MAX_TOKENS",
    "CONTINUATION",
    "SAFETY",
    "RECITATION",
    "LANGUAGE",
    "OTHER",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "MALFORMED_FUNCTION_CALL",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "TOO_MANY_TOOL_CALLS",
    "MALFORMED_RESPONSE",
    "NO_IMAGE",
    "IMAGE_RECITATION",
    "IMAGE_OTHER",
    "ESCALATION",
    "UNEXPECTED_TOOL_CALL",
    "MISSING_THOUGHT_SIGNATURE",
]


class Candidates(TypedDict, total=False):
    index: int
    content: HttpxContentType
    finishReason: GeminiFinishReason
    safetyRatings: list[SafetyRatings]
    citationMetadata: CitationMetadata | tuple[CitationMetadata, ...]
    groundingMetadata: GroundingMetadata | tuple[GroundingMetadata, ...]
    finishMessage: str
    logprobsResult: LogprobsResult
    urlContextMetadata: UrlContextMetadata | tuple[UrlContextMetadata, ...]
    continuationToken: ReadOnly[str]


class PromptFeedback(TypedDict):
    blockReason: str
    safetyRatings: list[SafetyRatings]
    blockReasonMessage: str


class GenerateContentResponseBody(TypedDict, total=False):
    candidates: list[Candidates]
    promptFeedback: PromptFeedback
    usageMetadata: Required[UsageMetadata]
    responseId: str


class FineTuneHyperparameters(TypedDict, total=False):
    epoch_count: int | None
    learning_rate_multiplier: float | None
    adapter_size: (
        Literal[
            "ADAPTER_SIZE_UNSPECIFIED",
            "ADAPTER_SIZE_ONE",
            "ADAPTER_SIZE_FOUR",
            "ADAPTER_SIZE_EIGHT",
            "ADAPTER_SIZE_SIXTEEN",
        ]
        | None
    )


class FineTunesupervisedTuningSpec(TypedDict, total=False):
    training_dataset_uri: str
    validation_dataset: str | None
    tuned_model_display_name: str | None
    hyperParameters: FineTuneHyperparameters | None


class FineTuneJobCreate(TypedDict, total=False):
    baseModel: str
    supervisedTuningSpec: FineTunesupervisedTuningSpec
    tunedModelDisplayName: str | None


class ResponseSupervisedTuningSpec(TypedDict, total=False):
    trainingDatasetUri: str | None
    hyperParameters: FineTuneHyperparameters | None


class ResponseTuningJob(TypedDict):
    name: str | None
    tunedModelDisplayName: str | None
    baseModel: str | None
    supervisedTuningSpec: ResponseSupervisedTuningSpec | None
    state: (
        Literal[
            "JOB_STATE_PENDING", "JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"
        ]
        | None
    )
    createTime: str | None
    updateTime: str | None


class VideoSegmentConfig(TypedDict, total=False):
    startOffsetSec: int
    endOffsetSec: int
    intervalSec: int


class InstanceVideo(TypedDict, total=False):
    gcsUri: str
    videoSegmentConfig: VideoSegmentConfig


class InstanceImage(TypedDict, total=False):
    gcsUri: str | None
    bytesBase64Encoded: str | None
    mimeType: str | None


class Instance(TypedDict, total=False):
    text: str
    image: InstanceImage
    video: InstanceVideo


class VertexMultimodalEmbeddingRequest(TypedDict, total=False):
    instances: Required[list[Instance]]
    parameters: dict
    labels: ReadOnly[Mapping[str, str]]


class VideoEmbedding(TypedDict):
    startOffsetSec: int
    endOffsetSec: int
    embedding: list[float]


class MultimodalPrediction(TypedDict, total=False):
    textEmbedding: list[float]
    imageEmbedding: list[float]
    videoEmbeddings: list[VideoEmbedding]


class MultimodalPredictions(TypedDict):
    predictions: list[MultimodalPrediction]


class VertexAICachedContentResponseObject(TypedDict):
    name: str
    model: str


class TaskTypeEnum(Enum):
    TASK_TYPE_UNSPECIFIED = "TASK_TYPE_UNSPECIFIED"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    SEMANTIC_SIMILARITY = "SEMANTIC_SIMILARITY"
    CLASSIFICATION = "CLASSIFICATION"
    CLUSTERING = "CLUSTERING"
    QUESTION_ANSWERING = "QUESTION_ANSWERING"
    FACT_VERIFICATION = "FACT_VERIFICATION"


class VertexAITextEmbeddingsRequestBody(TypedDict, total=False):
    content: Required[ContentType]
    taskType: TaskTypeEnum
    title: str
    outputDimensionality: int


class ContentEmbeddings(TypedDict):
    values: list[int]


class VertexAITextEmbeddingsResponseObject(TypedDict):
    embedding: ContentEmbeddings


class EmbedContentRequest(VertexAITextEmbeddingsRequestBody):
    model: Required[str]


class VertexAIBatchEmbeddingsRequestBody(TypedDict, total=False):
    requests: list[EmbedContentRequest]


class VertexAIBatchEmbeddingsResponseObject(TypedDict):
    embeddings: list[ContentEmbeddings]
    usageMetadata: NotRequired[ReadOnly[object]]


class GeminiEmbedContentRequestBody(TypedDict, total=False):
    content: Required[ContentType]
    taskType: TaskTypeEnum
    title: str
    outputDimensionality: int


class GeminiEmbedContentResponseObject(TypedDict):
    embedding: ContentEmbeddings


# Vertex AI Batch Prediction


class GcsSource(TypedDict):
    uris: list[str]


class InputConfig(TypedDict):
    instancesFormat: str
    gcsSource: GcsSource


class GcsDestination(TypedDict):
    outputUriPrefix: str


class OutputConfig(TypedDict, total=False):
    predictionsFormat: str
    gcsDestination: GcsDestination


class OutputInfo(TypedDict, total=False):
    gcsOutputDirectory: str


class GcsBucketResponse(TypedDict):
    """
    TypedDict for GCS bucket upload response

    Attributes:
        kind: The kind of item this is. For objects, this is always storage#object
        id: The ID of the object
        selfLink: The link to this object
        mediaLink: The link to download the object
        name: The name of the object
        bucket: The name of the bucket containing this object
        generation: The content generation of this object
        metageneration: The metadata generation of this object
        contentType: The content type of the object
        storageClass: The storage class of the object
        size: The size of the object in bytes
        md5Hash: The MD5 hash of the object
        crc32c: The CRC32c checksum of the object
        etag: The ETag of the object
        timeCreated: The creation time of the object
        updated: The last update time of the object
        timeStorageClassUpdated: The time the storage class was last updated
        timeFinalized: The time the object was finalized
    """

    kind: Literal["storage#object"]
    id: str
    selfLink: str
    mediaLink: str
    name: str
    bucket: str
    generation: str
    metageneration: str
    contentType: str
    storageClass: str
    size: str
    md5Hash: str
    crc32c: str
    etag: str
    timeCreated: str
    updated: str
    timeStorageClassUpdated: str
    timeFinalized: str


class VertexAIBatchPredictionJob(TypedDict):
    displayName: str
    model: str
    inputConfig: InputConfig
    outputConfig: OutputConfig
    labels: NotRequired[ReadOnly[Mapping[str, str]]]


class VertexRpcStatus(TypedDict, total=False):
    code: ReadOnly[int]
    message: ReadOnly[str]


class VertexCompletionStats(TypedDict, total=False):
    successfulCount: ReadOnly[int | str]
    failedCount: ReadOnly[int | str]
    incompleteCount: ReadOnly[int | str]


class VertexBatchPredictionResponse(TypedDict, total=False):
    name: str
    displayName: str
    model: str
    inputConfig: InputConfig
    outputConfig: OutputConfig
    outputInfo: OutputInfo
    state: str
    createTime: str
    startTime: ReadOnly[str]
    endTime: ReadOnly[str]
    updateTime: str
    modelVersionId: str
    completionStats: ReadOnly[VertexCompletionStats]
    error: ReadOnly[VertexRpcStatus]


class VertexVideoImage(TypedDict, total=False):
    """Image input for video generation"""

    bytesBase64Encoded: str
    mimeType: str


class VertexVideoGenerationInstance(TypedDict, total=False):
    """Instance object for Vertex AI video generation request"""

    prompt: Required[str]
    image: VertexVideoImage


class VertexVideoGenerationParameters(TypedDict, total=False):
    """Parameters for Vertex AI video generation"""

    aspectRatio: Literal["9:16", "16:9"]
    durationSeconds: int


class VertexVideoGenerationRequest(TypedDict):
    """Complete request body for Vertex AI video generation"""

    instances: Required[list[VertexVideoGenerationInstance]]
    parameters: VertexVideoGenerationParameters


class VertexVideoOutput(TypedDict, total=False):
    """Video output in response"""

    bytesBase64Encoded: str
    mimeType: str
    gcsUri: str


class VertexVideoGenerationResponse(TypedDict, total=False):
    """Response body for Vertex AI video generation"""

    name: str
    done: bool
    response: ReadOnly[dict[str, object]]
    metadata: ReadOnly[dict[str, object]]
    error: ReadOnly[dict[str, object]]


VERTEX_CREDENTIALS_TYPES = str | dict[str, str]


class VertexAccessTokenResolver(Protocol):
    """Resolves a Google OAuth access token and the project id it belongs to."""

    async def __call__(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]: ...


class VertexPartnerProvider(str, Enum):
    mistralai = "mistralai"
    llama = "llama"
    ai21 = "ai21"
    claude = "claude"


VERTEX_AI_PROVIDER_METADATA_FIELDS: Final = (
    "vertex_ai_grounding_metadata",
    "vertex_ai_url_context_metadata",
    "vertex_ai_safety_ratings",
    "vertex_ai_safety_results",
    "vertex_ai_citation_metadata",
)
