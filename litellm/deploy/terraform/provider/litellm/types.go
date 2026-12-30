package litellm

import (
	"bytes"
	"encoding/json"
	"strings"
)

// ProviderConfig holds the configuration for the LiteLLM provider.
type ProviderConfig struct {
	APIBase            string
	APIKey             string
	InsecureSkipVerify bool
}

// ErrorResponse represents an error response from the API.
type ErrorResponse struct {
	Error struct {
		Message interface{} `json:"message"`
	} `json:"error"`
	Detail struct {
		Error string `json:"error"`
	} `json:"detail"`
}

// ModelResponse represents a response from the API containing model information.
type ModelResponse struct {
	ModelName     string                 `json:"model_name"`
	LiteLLMParams LiteLLMParams          `json:"litellm_params"`
	ModelInfo     ModelInfo              `json:"model_info"`
	Additional    map[string]interface{} `json:"additional"`
}

// ModelInfoPatch is the body for PATCH /model/{id}/update; display_name is sent even when empty so it can be cleared.
type ModelInfoPatch struct {
	ModelInfo ModelInfoPatchFields `json:"model_info"`
}

type ModelInfoPatchFields struct {
	ID          string `json:"id"`
	DisplayName string `json:"display_name"`
}

type ModelAccessGroupsPatch struct {
	ModelInfo ModelAccessGroupsPatchFields `json:"model_info"`
}

type ModelAccessGroupsPatchFields struct {
	ID           string   `json:"id"`
	AccessGroups []string `json:"access_groups"`
}

// ModelRequest represents a request to create or update a model.
type ModelRequest struct {
	ModelName     string                 `json:"model_name"`
	LiteLLMParams map[string]interface{} `json:"litellm_params"`
	ModelInfo     ModelInfo              `json:"model_info"`
	Additional    map[string]interface{} `json:"additional"`
}

type TeamInfoResponse struct {
	TeamID   string       `json:"team_id"`
	TeamInfo TeamResponse `json:"team_info"`
}

// TeamResponse represents a response from the API containing team information.
type TeamResponse struct {
	ObjectPermission         map[string]interface{} `json:"object_permission"`
	TeamID                   string                 `json:"team_id,omitempty"`
	TeamAlias                string                 `json:"team_alias,omitempty"`
	OrganizationID           string                 `json:"organization_id,omitempty"`
	Metadata                 map[string]interface{} `json:"metadata,omitempty"`
	TPMLimit                 *int                   `json:"tpm_limit,omitempty"`
	RPMLimit                 *int                   `json:"rpm_limit,omitempty"`
	MaxBudget                *float64               `json:"max_budget,omitempty"`
	SoftBudget               *float64               `json:"soft_budget,omitempty"`
	BudgetDuration           string                 `json:"budget_duration,omitempty"`
	BudgetLimits             []teamBudgetLimit      `json:"budget_limits,omitempty"`
	Models                   []string               `json:"models"`
	Blocked                  bool                   `json:"blocked,omitempty"`
	TeamMemberPermissions    []string               `json:"team_member_permissions,omitempty"`
	ModelAliases             map[string]interface{} `json:"model_aliases,omitempty"`
	Guardrails               []string               `json:"guardrails,omitempty"`
	Prompts                  []string               `json:"prompts,omitempty"`
	TeamMemberBudget         *float64               `json:"team_member_budget,omitempty"`
	TeamMemberBudgetDuration string                 `json:"team_member_budget_duration,omitempty"`
	TeamMemberRPMLimit       *int                   `json:"team_member_rpm_limit,omitempty"`
	TeamMemberTPMLimit       *int                   `json:"team_member_tpm_limit,omitempty"`
	TeamMemberKeyDuration    string                 `json:"team_member_key_duration,omitempty"`
	ModelRPMLimit            map[string]interface{} `json:"model_rpm_limit,omitempty"`
	ModelTPMLimit            map[string]interface{} `json:"model_tpm_limit,omitempty"`
	AllowedPassthroughRoutes []string               `json:"allowed_passthrough_routes,omitempty"`
	RouterSettings           map[string]interface{} `json:"router_settings,omitempty"`
	TeamMemberBudgetTable    *TeamMemberBudgetTable `json:"team_member_budget_table,omitempty"`
}

type teamBudgetLimit struct {
	BudgetDuration string  `json:"budget_duration"`
	MaxBudget      float64 `json:"max_budget"`
}

// TeamMemberBudgetTable is the team's default member budget row returned by /team/info.
type TeamMemberBudgetTable struct {
	MaxBudget      *float64               `json:"max_budget,omitempty"`
	BudgetDuration string                 `json:"budget_duration,omitempty"`
	RPMLimit       *int                   `json:"rpm_limit,omitempty"`
	TPMLimit       *int                   `json:"tpm_limit,omitempty"`
	ModelMaxBudget map[string]interface{} `json:"model_max_budget,omitempty"`
}

// OrganizationResponse represents a response from the API containing organization information.
type OrganizationResponse struct {
	BudgetID          string                 `json:"budget_id"`
	Budget            *organizationBudget    `json:"litellm_budget_table"`
	OrganizationID    string                 `json:"organization_id,omitempty"`
	OrganizationAlias string                 `json:"organization_alias,omitempty"`
	Metadata          map[string]interface{} `json:"metadata,omitempty"`
	Models            []string               `json:"models,omitempty"`
	MaxBudget         *float64               `json:"max_budget,omitempty"`
	BudgetDuration    string                 `json:"budget_duration,omitempty"`
	TPMLimit          *int                   `json:"tpm_limit,omitempty"`
	RPMLimit          *int                   `json:"rpm_limit,omitempty"`
	Blocked           bool                   `json:"blocked,omitempty"`
}

// LiteLLMParams represents the parameters for LiteLLM.
type LiteLLMParams struct {
	CustomLLMProvider              string                 `json:"custom_llm_provider"`
	TPM                            int                    `json:"tpm,omitempty"`
	RPM                            int                    `json:"rpm,omitempty"`
	ReasoningEffort                string                 `json:"reasoning_effort,omitempty"`
	Thinking                       map[string]interface{} `json:"thinking,omitempty"`
	MergeReasoningContentInChoices bool                   `json:"merge_reasoning_content_in_choices,omitempty"`
	APIKey                         string                 `json:"api_key,omitempty"`
	APIBase                        string                 `json:"api_base,omitempty"`
	APIVersion                     string                 `json:"api_version,omitempty"`
	Model                          string                 `json:"model"`
	InputCostPerToken              *float64               `json:"input_cost_per_token,omitempty"`
	OutputCostPerToken             *float64               `json:"output_cost_per_token,omitempty"`
	CacheReadInputTokenCost        *float64               `json:"cache_read_input_token_cost,omitempty"`
	CacheCreationInputTokenCost    *float64               `json:"cache_creation_input_token_cost,omitempty"`
	InputCostPerPixel              float64                `json:"input_cost_per_pixel,omitempty"`
	OutputCostPerPixel             float64                `json:"output_cost_per_pixel,omitempty"`
	InputCostPerSecond             float64                `json:"input_cost_per_second,omitempty"`
	OutputCostPerSecond            float64                `json:"output_cost_per_second,omitempty"`
	AWSAccessKeyID                 string                 `json:"aws_access_key_id,omitempty"`
	AWSSecretAccessKey             string                 `json:"aws_secret_access_key,omitempty"`
	AWSRegionName                  string                 `json:"aws_region_name,omitempty"`
	AWSSessionName                 string                 `json:"aws_session_name,omitempty"`
	AWSRoleName                    string                 `json:"aws_role_name,omitempty"`
	VertexProject                  string                 `json:"vertex_project,omitempty"`
	VertexLocation                 string                 `json:"vertex_location,omitempty"`
	VertexCredentials              string                 `json:"vertex_credentials,omitempty"`
	AdditionalDropParams           interface{}            `json:"additional_drop_params,omitempty"`
}

// ModelInfo represents information about a model.
type ModelInfo struct {
	BatchEnqueuedTokenLimit *int              `json:"batch_enqueued_token_limit,omitempty"`
	CodexPriority           *int              `json:"codex_priority,omitempty"`
	ID                      string            `json:"id"`
	DBModel                 bool              `json:"db_model"`
	BaseModel               string            `json:"base_model,omitempty"`
	Tier                    string            `json:"tier,omitempty"`
	Mode                    string            `json:"mode"`
	TeamID                  string            `json:"team_id,omitempty"`
	DisplayName             string            `json:"display_name,omitempty"`
	AccessGroups            modelAccessGroups `json:"access_groups,omitempty"`
}

type modelAccessGroups []string

// UnmarshalJSON reads the groups the proxy derives from the stored value: a list's items as text, or a text's characters.
func (g *modelAccessGroups) UnmarshalJSON(data []byte) error {
	*g = nil
	var text string
	if err := json.Unmarshal(data, &text); err == nil {
		*g = strings.Split(text, "")
		return nil
	}
	var items []json.RawMessage
	if err := json.Unmarshal(data, &items); err != nil {
		return nil
	}
	for _, item := range items {
		group, err := accessGroupText(item)
		if err != nil {
			return err
		}
		*g = append(*g, group)
	}
	return nil
}

func accessGroupText(item json.RawMessage) (string, error) {
	switch string(item) {
	case "null":
		return "None", nil
	case "true":
		return "True", nil
	case "false":
		return "False", nil
	}
	if item[0] == '"' {
		var text string
		err := json.Unmarshal(item, &text)
		return text, err
	}
	var compact bytes.Buffer
	err := json.Compact(&compact, item)
	return compact.String(), err
}

// Key represents a LiteLLM API key.
type Key struct {
	ObjectPermission         map[string]interface{} `json:"object_permission,omitempty"`
	LensEnabled              *bool                  `json:"-"`
	UpdateLensEnabled        bool                   `json:"-"`
	UpdateAllowedIPs         bool                   `json:"-"`
	Key                      string                 `json:"key,omitempty"`
	TokenID                  string                 `json:"token_id,omitempty"`
	KeyType                  string                 `json:"key_type,omitempty"`
	Models                   []string               `json:"models"`
	Spend                    float64                `json:"spend,omitempty"`
	MaxBudget                *float64               `json:"max_budget,omitempty"`
	UserID                   string                 `json:"user_id,omitempty"`
	TeamID                   string                 `json:"team_id,omitempty"`
	MaxParallelRequests      *int                   `json:"max_parallel_requests,omitempty"`
	Metadata                 map[string]interface{} `json:"metadata,omitempty"`
	TPMLimit                 *int                   `json:"tpm_limit,omitempty"`
	RPMLimit                 *int                   `json:"rpm_limit,omitempty"`
	BudgetDuration           string                 `json:"budget_duration,omitempty"`
	AllowedCacheControls     []string               `json:"allowed_cache_controls,omitempty"`
	SoftBudget               *float64               `json:"soft_budget,omitempty"`
	KeyAlias                 string                 `json:"key_alias,omitempty"`
	Duration                 string                 `json:"duration,omitempty"`
	Aliases                  map[string]interface{} `json:"aliases,omitempty"`
	Config                   map[string]interface{} `json:"config,omitempty"`
	Permissions              map[string]interface{} `json:"permissions,omitempty"`
	ModelMaxBudget           map[string]interface{} `json:"model_max_budget,omitempty"`
	ModelRPMLimit            map[string]interface{} `json:"model_rpm_limit,omitempty"`
	ModelTPMLimit            map[string]interface{} `json:"model_tpm_limit,omitempty"`
	Guardrails               []string               `json:"guardrails,omitempty"`
	Blocked                  bool                   `json:"blocked"`
	Tags                     []string               `json:"tags,omitempty"`
	BudgetID                 string                 `json:"budget_id,omitempty"`
	EnforcedParams           []string               `json:"enforced_params,omitempty"`
	AllowedRoutes            []string               `json:"allowed_routes,omitempty"`
	AllowedIPs               []string               `json:"allowed_ips,omitempty"`
	AllowedPassthroughRoutes []string               `json:"allowed_passthrough_routes,omitempty"`
	RPMLimitType             string                 `json:"rpm_limit_type,omitempty"`
	TPMLimitType             string                 `json:"tpm_limit_type,omitempty"`
	Prompts                  []string               `json:"prompts,omitempty"`
	OrganizationID           string                 `json:"organization_id,omitempty"`
	ProjectID                string                 `json:"project_id,omitempty"`
}

// KeyResponse represents a response from the API containing key information.
type KeyResponse struct {
	Key string `json:"key"`
}

// MCPServerCostInfo represents cost information for MCP server tools.
type MCPServerCostInfo struct {
	DefaultCostPerQuery    float64            `json:"default_cost_per_query,omitempty"`
	ToolNameToCostPerQuery map[string]float64 `json:"tool_name_to_cost_per_query,omitempty"`
}

// MCPInfo represents MCP server information and configuration.
type MCPInfo struct {
	ServerName        string             `json:"server_name,omitempty"`
	Description       string             `json:"description,omitempty"`
	LogoURL           string             `json:"logo_url,omitempty"`
	MCPServerCostInfo *MCPServerCostInfo `json:"mcp_server_cost_info,omitempty"`
}

// MCPServerRequest represents a request to create or update an MCP server.
type MCPServerRequest struct {
	ServerID        string            `json:"server_id,omitempty"`
	ServerName      string            `json:"server_name"`
	Alias           string            `json:"alias,omitempty"`
	Description     string            `json:"description,omitempty"`
	Transport       string            `json:"transport"`
	SpecVersion     string            `json:"spec_version,omitempty"`
	AuthType        string            `json:"auth_type,omitempty"`
	URL             string            `json:"url"`
	MCPInfo         *MCPInfo          `json:"mcp_info,omitempty"`
	MCPAccessGroups []string          `json:"mcp_access_groups,omitempty"`
	AllowedTools    []string          `json:"allowed_tools,omitempty"`
	ExtraHeaders    []string          `json:"extra_headers,omitempty"`
	AllowAllKeys    *bool             `json:"allow_all_keys,omitempty"`
	Command         string            `json:"command,omitempty"`
	Args            []string          `json:"args,omitempty"`
	Env             map[string]string `json:"env,omitempty"`
	Credentials     *MCPCredentials   `json:"credentials,omitempty"`

	Issuer                string `json:"issuer,omitempty"`
	AuthorizationURL      string `json:"authorization_url,omitempty"`
	TokenURL              string `json:"token_url,omitempty"`
	RegistrationURL       string `json:"registration_url,omitempty"`
	OAuth2Flow            string `json:"oauth2_flow,omitempty"`
	TokenExchangeEndpoint string `json:"token_exchange_endpoint,omitempty"`
	Audience              string `json:"audience,omitempty"`
	SubjectTokenType      string `json:"subject_token_type,omitempty"`
	TokenExchangeProfile  string `json:"token_exchange_profile,omitempty"`

	ForwardClientMeta    bool                     `json:"forward_client_meta,omitempty"`
	OAuthIdentityBinding *mcpOAuthIdentityBinding `json:"oauth_identity_binding,omitempty"`
	AdditionalAuth       json.RawMessage          `json:"auth_profiles,omitempty"`
}

type MCPCredentials struct {
	Scopes                     []string `json:"scopes,omitempty"`
	TokenEndpointAuthMethod    string   `json:"token_endpoint_auth_method,omitempty"`
	UpstreamResource           string   `json:"upstream_resource,omitempty"`
	ClientPrivateKeyID         string   `json:"client_private_key_id,omitempty"`
	ClientAssertionSigningAlg  string   `json:"client_assertion_signing_alg,omitempty"`
	IDJAGResourceTokenEndpoint string   `json:"id_jag_resource_token_endpoint,omitempty"`
	IDJAGResource              string   `json:"id_jag_resource,omitempty"`
	IDJAGResourceClientID      string   `json:"id_jag_resource_client_id,omitempty"`
	IDJAGSubjectSource         string   `json:"id_jag_subject_source,omitempty"`
	ClientPrivateKey           string   `json:"client_private_key,omitempty"`
	IDJAGResourceClientSecret  string   `json:"id_jag_resource_client_secret,omitempty"`
	AuthValue                  string   `json:"auth_value,omitempty"`
	ClientID                   string   `json:"client_id,omitempty"`
	ClientSecret               string   `json:"client_secret,omitempty"`
	AWSAccessKeyID             string   `json:"aws_access_key_id,omitempty"`
	AWSSecretAccessKey         string   `json:"aws_secret_access_key,omitempty"`
	AWSSessionToken            string   `json:"aws_session_token,omitempty"`
	AWSRegionName              string   `json:"aws_region_name,omitempty"`
	AWSServiceName             string   `json:"aws_service_name,omitempty"`
	AWSRoleName                string   `json:"aws_role_name,omitempty"`
	AWSSessionName             string   `json:"aws_session_name,omitempty"`
}

// MCPServerResponse represents a response from the API containing MCP server information.
type MCPServerResponse struct {
	ServerID         string              `json:"server_id"`
	ServerName       string              `json:"server_name"`
	Alias            string              `json:"alias,omitempty"`
	Description      string              `json:"description,omitempty"`
	URL              string              `json:"url"`
	Transport        string              `json:"transport"`
	SpecVersion      string              `json:"spec_version,omitempty"`
	AuthType         string              `json:"auth_type,omitempty"`
	CreatedAt        string              `json:"created_at,omitempty"`
	CreatedBy        string              `json:"created_by,omitempty"`
	UpdatedAt        string              `json:"updated_at,omitempty"`
	UpdatedBy        string              `json:"updated_by,omitempty"`
	Teams            []map[string]string `json:"teams,omitempty"`
	MCPAccessGroups  []string            `json:"mcp_access_groups,omitempty"`
	AllowedTools     []string            `json:"allowed_tools,omitempty"`
	ExtraHeaders     []string            `json:"extra_headers,omitempty"`
	AllowAllKeys     bool                `json:"allow_all_keys,omitempty"`
	MCPInfo          *MCPInfo            `json:"mcp_info,omitempty"`
	Status           string              `json:"status,omitempty"`
	LastHealthCheck  string              `json:"last_health_check,omitempty"`
	HealthCheckError string              `json:"health_check_error,omitempty"`
	Command          string              `json:"command,omitempty"`
	Args             []string            `json:"args,omitempty"`
	Env              map[string]string   `json:"env,omitempty"`

	Credentials           json.RawMessage `json:"credentials"`
	Issuer                string          `json:"issuer,omitempty"`
	AuthorizationURL      string          `json:"authorization_url,omitempty"`
	TokenURL              string          `json:"token_url,omitempty"`
	RegistrationURL       string          `json:"registration_url,omitempty"`
	OAuth2Flow            string          `json:"oauth2_flow,omitempty"`
	TokenExchangeEndpoint string          `json:"token_exchange_endpoint,omitempty"`
	Audience              string          `json:"audience,omitempty"`
	SubjectTokenType      string          `json:"subject_token_type,omitempty"`
	TokenExchangeProfile  string          `json:"token_exchange_profile,omitempty"`

	ForwardClientMeta    *bool                           `json:"forward_client_meta"`
	OAuthIdentityBinding optionalMCPOAuthIdentityBinding `json:"oauth_identity_binding"`
	AuthProfiles         json.RawMessage                 `json:"auth_profiles"`
}

// CredentialRequest represents a request to create or update a credential.
type CredentialRequest struct {
	CredentialName   string                 `json:"credential_name"`
	CredentialInfo   map[string]interface{} `json:"credential_info,omitempty"`
	CredentialValues map[string]interface{} `json:"credential_values,omitempty"`
	ModelID          string                 `json:"model_id,omitempty"`
}

// CredentialResponse represents a response from the API containing credential information.
type CredentialResponse struct {
	CredentialName   string                 `json:"credential_name"`
	CredentialInfo   map[string]interface{} `json:"credential_info,omitempty"`
	CredentialValues map[string]interface{} `json:"credential_values,omitempty"`
}

// VectorStoreRequest represents a request to create or update a vector store.
type VectorStoreRequest struct {
	VectorStoreID          string                 `json:"vector_store_id,omitempty"`
	CustomLLMProvider      string                 `json:"custom_llm_provider"`
	VectorStoreName        string                 `json:"vector_store_name"`
	VectorStoreDescription string                 `json:"vector_store_description,omitempty"`
	VectorStoreMetadata    map[string]interface{} `json:"vector_store_metadata,omitempty"`
	LiteLLMCredentialName  string                 `json:"litellm_credential_name,omitempty"`
	LiteLLMParams          map[string]interface{} `json:"litellm_params,omitempty"`
}

// VectorStoreResponse represents a response from the API containing vector store information.
type VectorStoreResponse struct {
	VectorStoreID          string                 `json:"vector_store_id"`
	CustomLLMProvider      string                 `json:"custom_llm_provider"`
	VectorStoreName        string                 `json:"vector_store_name"`
	VectorStoreDescription string                 `json:"vector_store_description,omitempty"`
	VectorStoreMetadata    map[string]interface{} `json:"vector_store_metadata,omitempty"`
	CreatedAt              string                 `json:"created_at,omitempty"`
	UpdatedAt              string                 `json:"updated_at,omitempty"`
	LiteLLMCredentialName  string                 `json:"litellm_credential_name,omitempty"`
	LiteLLMParams          map[string]interface{} `json:"litellm_params,omitempty"`
}

// VectorStoreListResponse represents a response from the API containing a list of vector stores.
type VectorStoreListResponse struct {
	Object      string                `json:"object"`
	Data        []VectorStoreResponse `json:"data"`
	TotalCount  int                   `json:"total_count"`
	CurrentPage int                   `json:"current_page"`
	TotalPages  int                   `json:"total_pages"`
}

// VectorStoreDeleteRequest represents a request to delete a vector store.
type VectorStoreDeleteRequest struct {
	VectorStoreID string `json:"vector_store_id"`
}

// VectorStoreInfoRequest represents a request to get vector store information.
type VectorStoreInfoRequest struct {
	VectorStoreID string `json:"vector_store_id"`
}

type JWTKeyMappingRequest struct {
	JWTIssuer     string `json:"jwt_issuer,omitempty"`
	JWTClaimName  string `json:"jwt_claim_name"`
	JWTClaimValue string `json:"jwt_claim_value"`
	Key           string `json:"key,omitempty"`
	Token         string `json:"token,omitempty"`
	Description   string `json:"description,omitempty"`
}

type JWTKeyMappingUpdateRequest struct {
	ID          string `json:"id"`
	JWTIssuer   string `json:"jwt_issuer"`
	Key         string `json:"key,omitempty"`
	Token       string `json:"token,omitempty"`
	Description string `json:"description"`
	IsActive    bool   `json:"is_active"`
}

type JWTKeyMappingDeleteRequest struct {
	ID string `json:"id"`
}

type JWTKeyMappingResponse struct {
	ID            string `json:"id"`
	JWTIssuer     string `json:"jwt_issuer,omitempty"`
	JWTClaimName  string `json:"jwt_claim_name"`
	JWTClaimValue string `json:"jwt_claim_value"`
	Description   string `json:"description,omitempty"`
	IsActive      bool   `json:"is_active"`
	CreatedAt     string `json:"created_at,omitempty"`
	UpdatedAt     string `json:"updated_at,omitempty"`
	CreatedBy     string `json:"created_by,omitempty"`
	UpdatedBy     string `json:"updated_by,omitempty"`
}
