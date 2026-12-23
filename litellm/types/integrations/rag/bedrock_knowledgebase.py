from collections.abc import Mapping
from typing import Literal, TypeAlias

from typing_extensions import ReadOnly, TypedDict


class BedrockKBLocation(TypedDict, total=False):
    """Location information for a retrieved document."""

    type: ReadOnly[str]
    s3Location: ReadOnly[Mapping[str, str] | None]
    webLocation: ReadOnly[Mapping[str, str] | None]
    kendraDocumentLocation: ReadOnly[Mapping[str, str] | None]
    salesforceLocation: ReadOnly[Mapping[str, str] | None]
    sharePointLocation: ReadOnly[Mapping[str, str] | None]
    confluenceLocation: ReadOnly[Mapping[str, str] | None]
    googleDriveLocation: ReadOnly[Mapping[str, str] | None]
    oneDriveLocation: ReadOnly[Mapping[str, str] | None]
    customDocumentLocation: ReadOnly[Mapping[str, str] | None]
    sqlLocation: ReadOnly[Mapping[str, str] | None]


class BedrockKBRowValue(TypedDict):
    """Row value in a retrieved document."""

    columnName: str
    columnValue: str
    type: str


class BedrockKBContent(TypedDict, total=False):
    """Content of a retrieved document."""

    type: str
    text: str | None
    byteContent: str | None
    row: list[BedrockKBRowValue] | None


class BedrockKBRetrievalResult(TypedDict, total=False):
    """Individual result from a knowledge base retrieval."""

    content: BedrockKBContent | None
    location: BedrockKBLocation | None
    score: float | None
    metadata: dict[str, object] | None


class BedrockKBResponse(TypedDict, total=False):
    """Response from a Bedrock Knowledge Base retrieval request."""

    guardrailAction: Literal["INTERVENED", "NONE"] | None
    nextToken: str | None
    retrievalResults: list[BedrockKBRetrievalResult] | None


################ Bedrock Knowledge Base Request Types #################
#########################################################################
#########################################################################


class BedrockKBMetadataAttribute(TypedDict, total=False):
    """Metadata attribute configuration for implicit filtering."""

    description: str | None
    key: str | None
    type: str | None


class BedrockKBImplicitFilterConfiguration(TypedDict, total=False):
    """Configuration for implicit filtering."""

    metadataAttributes: list[BedrockKBMetadataAttribute] | None
    modelArn: str | None


class BedrockKBSelectiveModeConfiguration(TypedDict, total=False):
    """Configuration for selective mode in reranking."""

    # This can be expanded based on actual requirements


class BedrockKBRerankingConfiguration(TypedDict, total=False):
    """Configuration for reranking in vector search."""

    bedrockRerankingConfiguration: dict[str, object] | None  # This could be further typed if needed
    type: str | None


class BedrockKBVectorSearchConfiguration(TypedDict, total=False):
    """Configuration for vector search."""

    filter: dict[str, object] | None
    implicitFilterConfiguration: BedrockKBImplicitFilterConfiguration | None
    numberOfResults: int | None
    overrideSearchType: str | None
    rerankingConfiguration: BedrockKBRerankingConfiguration | None


class BedrockKBRetrievalConfiguration(TypedDict, total=False):
    """Configuration for retrieval."""

    vectorSearchConfiguration: BedrockKBVectorSearchConfiguration | None


BedrockKBImageFormat: TypeAlias = Literal["png", "jpeg", "gif", "webp"]


class BedrockKBInputImage(TypedDict):
    format: ReadOnly[BedrockKBImageFormat]
    inlineContent: ReadOnly[str]


class BedrockKBRetrievalQuery(TypedDict, total=False):
    """Query structure for retrieval."""

    text: str | None
    type: ReadOnly[Literal["TEXT", "IMAGE"]]
    image: ReadOnly[BedrockKBInputImage]


class BedrockKBGuardrailConfiguration(TypedDict, total=False):
    """Configuration for guardrails."""

    guardrailId: str | None
    guardrailVersion: str | None


class BedrockKBUserContext(TypedDict):
    userId: ReadOnly[str]


#########################################################################
#########################################################################
#########################################################################
