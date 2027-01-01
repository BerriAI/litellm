package litellm

import (
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

func resourceLiteLLMMCPServer() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMMCPServerCreate,
		Read:   resourceLiteLLMMCPServerRead,
		Update: resourceLiteLLMMCPServerUpdate,
		Delete: resourceLiteLLMMCPServerDelete,
		Importer: &schema.ResourceImporter{
			StateContext: schema.ImportStatePassthroughContext,
		},

		Schema: map[string]*schema.Schema{
			"issuer":                                   {Type: schema.TypeString, Optional: true, Computed: true},
			"authorization_url":                        {Type: schema.TypeString, Optional: true, Computed: true},
			"token_url":                                {Type: schema.TypeString, Optional: true, Computed: true},
			"registration_url":                         {Type: schema.TypeString, Optional: true, Computed: true},
			"oauth2_flow":                              {Type: schema.TypeString, Optional: true, Computed: true, ValidateFunc: validation.StringInSlice([]string{"client_credentials", "authorization_code"}, false)},
			"token_exchange_endpoint":                  {Type: schema.TypeString, Optional: true, Computed: true},
			"audience":                                 {Type: schema.TypeString, Optional: true, Computed: true},
			"subject_token_type":                       {Type: schema.TypeString, Optional: true, Computed: true},
			"token_exchange_profile":                   {Type: schema.TypeString, Optional: true, Computed: true},
			"token_endpoint_auth_method":               {Type: schema.TypeString, Optional: true, ValidateFunc: validation.StringInSlice([]string{"client_secret_basic", "client_secret_post"}, false)},
			"upstream_resource":                        {Type: schema.TypeString, Optional: true, Computed: true},
			"client_private_key_id":                    {Type: schema.TypeString, Optional: true},
			"client_assertion_signing_alg":             {Type: schema.TypeString, Optional: true},
			"id_jag_resource_token_endpoint":           {Type: schema.TypeString, Optional: true},
			"id_jag_resource":                          {Type: schema.TypeString, Optional: true},
			"id_jag_resource_client_id":                {Type: schema.TypeString, Optional: true},
			"id_jag_subject_source":                    {Type: schema.TypeString, Optional: true},
			"scopes":                                   {Type: schema.TypeList, Optional: true, Computed: true, Elem: &schema.Schema{Type: schema.TypeString}},
			"client_private_key_wo":                    {Type: schema.TypeString, Optional: true, WriteOnly: true, Sensitive: true, RequiredWith: []string{"client_private_key_wo_version"}},
			"client_private_key_wo_version":            {Type: schema.TypeInt, Optional: true, RequiredWith: []string{"client_private_key_wo"}},
			"id_jag_resource_client_secret_wo":         {Type: schema.TypeString, Optional: true, WriteOnly: true, Sensitive: true, RequiredWith: []string{"id_jag_resource_client_secret_wo_version"}},
			"id_jag_resource_client_secret_wo_version": {Type: schema.TypeInt, Optional: true, RequiredWith: []string{"id_jag_resource_client_secret_wo"}},
			"server_name": {
				Type:        schema.TypeString,
				Required:    true,
				Description: "Name of the MCP server",
			},
			"alias": {
				Type:        schema.TypeString,
				Optional:    true,
				Computed:    true,
				Description: "Alias for the MCP server",
			},
			"description": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Description of the MCP server",
			},
			"url": {
				Type:        schema.TypeString,
				Required:    true,
				Description: "URL of the MCP server",
			},
			"transport": {
				Type:     schema.TypeString,
				Required: true,
				ValidateFunc: validation.StringInSlice([]string{
					"http",
					"sse",
					"stdio",
				}, false),
				Description: "Transport type for the MCP server (http, sse, stdio)",
			},
			"spec_version": {
				Type:        schema.TypeString,
				Optional:    true,
				Default:     "2024-11-05",
				Description: "MCP specification version",
			},
			"auth_type": {
				Type:     schema.TypeString,
				Optional: true,
				Default:  "none",
				ValidateFunc: validation.StringInSlice([]string{
					"none",
					"api_key",
					"bearer",
					"bearer_token",
					"basic",
					"authorization",
					"oauth2",
					"aws_sigv4",
					"token",
					"oauth2_token_exchange",
					"oauth2_id_jag",
					"true_passthrough",
					"oauth_delegate",
				}, false),
				Description: "Authentication type the proxy uses against this server (none, api_key, bearer_token, basic, " +
					"authorization, oauth2, aws_sigv4, token, oauth2_token_exchange, oauth2_id_jag, true_passthrough, " +
					"oauth_delegate)",
			},
			"auth_value_wo": {
				Type:         schema.TypeString,
				Optional:     true,
				WriteOnly:    true,
				Sensitive:    true,
				RequiredWith: []string{"auth_value_wo_version"},
				Description: "Write-only credential for api_key, bearer_token, basic and authorization auth types " +
					"(the token or user:password). Sent to the proxy on every apply and never written to plan or " +
					"state. Requires Terraform 1.11 or later. Bump auth_value_wo_version to push a new value.",
			},
			"auth_value_wo_version": {
				Type:         schema.TypeInt,
				Optional:     true,
				RequiredWith: []string{"auth_value_wo"},
				Description:  "Version of auth_value_wo. Change it whenever auth_value_wo changes to trigger an update.",
			},
			"additional_auth_wo": {
				Type:         schema.TypeString,
				Optional:     true,
				WriteOnly:    true,
				Sensitive:    true,
				RequiredWith: []string{"additional_auth_wo_version"},
				ValidateFunc: validateMCPAdditionalAuthJSON,
				Description: "Write-only JSON array of named authentication accounts for this MCP server. " +
					"Each entry defines an id and either static token credentials or OAuth 2.0 client credentials. " +
					"Sent on creation or when additional_auth_wo_version changes and never written to plan or state. " +
					"Requires Terraform 1.11 or later. Send \"[]\" with a bumped version or remove both attributes to clear stored accounts.",
			},
			"additional_auth_wo_version": {
				Type:         schema.TypeInt,
				Optional:     true,
				RequiredWith: []string{"additional_auth_wo"},
				ValidateFunc: validation.IntAtLeast(1),
				Description:  "Positive integer version of additional_auth_wo (at least 1). Change it whenever additional_auth_wo changes to trigger an update.",
			},
			"client_id": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "OAuth 2.0 client id the proxy presents to the server's token endpoint (oauth2 auth types)",
			},
			"client_secret_wo": {
				Type:         schema.TypeString,
				Optional:     true,
				WriteOnly:    true,
				Sensitive:    true,
				RequiredWith: []string{"client_secret_wo_version", "client_id"},
				Description: "Write-only OAuth 2.0 client secret paired with client_id. Sent to the proxy on every " +
					"apply and never written to plan or state. Requires Terraform 1.11 or later. Bump " +
					"client_secret_wo_version to push a new value.",
			},
			"client_secret_wo_version": {
				Type:         schema.TypeInt,
				Optional:     true,
				RequiredWith: []string{"client_secret_wo"},
				Description:  "Version of client_secret_wo. Change it whenever client_secret_wo changes to trigger an update.",
			},
			"aws_access_key_id": {
				Type:        schema.TypeString,
				Optional:    true,
				Sensitive:   true,
				Description: "AWS access key ID for aws_sigv4 authentication",
			},
			"aws_secret_access_key_wo": {
				Type:         schema.TypeString,
				Optional:     true,
				WriteOnly:    true,
				Sensitive:    true,
				RequiredWith: []string{"aws_secret_access_key_wo_version"},
				Description: "Write-only AWS secret access key for aws_sigv4 authentication. Sent on creation, when switching " +
					"to aws_sigv4, or when aws_secret_access_key_wo_version changes. Never written to plan or state. " +
					"Requires Terraform 1.11 or later.",
			},
			"aws_secret_access_key_wo_version": {
				Type:         schema.TypeInt,
				Optional:     true,
				RequiredWith: []string{"aws_secret_access_key_wo"},
				Description:  "Version of aws_secret_access_key_wo. Change it whenever aws_secret_access_key_wo changes to trigger an update.",
			},
			"aws_session_token_wo": {
				Type:         schema.TypeString,
				Optional:     true,
				WriteOnly:    true,
				Sensitive:    true,
				RequiredWith: []string{"aws_session_token_wo_version"},
				Description: "Write-only AWS session token for temporary aws_sigv4 credentials. Sent on creation, when switching " +
					"to aws_sigv4, or when aws_session_token_wo_version changes. Never written to plan or state. " +
					"Requires Terraform 1.11 or later.",
			},
			"aws_session_token_wo_version": {
				Type:         schema.TypeInt,
				Optional:     true,
				RequiredWith: []string{"aws_session_token_wo"},
				Description:  "Version of aws_session_token_wo. Change it whenever aws_session_token_wo changes to trigger an update.",
			},
			"aws_region_name": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "AWS region name used for aws_sigv4 request signing",
			},
			"aws_service_name": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "AWS service name used for aws_sigv4 request signing",
			},
			"aws_role_name": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "AWS IAM role ARN to assume via STS for aws_sigv4 authentication",
			},
			"aws_session_name": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Session name passed to STS AssumeRole when aws_role_name is set",
			},
			"mcp_access_groups": {
				Type:        schema.TypeList,
				Optional:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "List of access groups for the MCP server",
			},
			"allowed_tools": {
				Type:        schema.TypeList,
				Optional:    true,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "List of tool names allowed to be called on this MCP server",
			},
			"extra_headers": {
				Type:        schema.TypeList,
				Optional:    true,
				Computed:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "List of client request header names forwarded to this MCP server",
			},
			"allow_all_keys": {
				Type:        schema.TypeBool,
				Optional:    true,
				Computed:    true,
				Description: "Whether all virtual keys are allowed to access this MCP server without explicit MCP grants",
			},
			"command": {
				Type:        schema.TypeString,
				Optional:    true,
				Description: "Command to run for stdio transport",
			},
			"args": {
				Type:        schema.TypeList,
				Optional:    true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Arguments for the command (stdio transport)",
			},
			"env": {
				Type:        schema.TypeMap,
				Optional:    true,
				Sensitive:   true,
				Elem:        &schema.Schema{Type: schema.TypeString},
				Description: "Environment variables for the command (stdio transport)",
			},
			"oauth_identity_binding": mcpOAuthIdentityBindingSchema(false),
			"forward_client_meta": {
				Type:        schema.TypeBool,
				Optional:    true,
				Computed:    true,
				Description: "Copy the client's custom params._meta keys onto upstream tools/call requests. Keys the MCP protocol or the gateway own are never forwarded",
			},
			"mcp_info": {
				Type:        schema.TypeList,
				Optional:    true,
				MaxItems:    1,
				Description: "MCP server information and configuration",
				Elem: &schema.Resource{
					Schema: map[string]*schema.Schema{
						"server_name": {
							Type:        schema.TypeString,
							Optional:    true,
							Description: "Server name in MCP info",
						},
						"description": {
							Type:        schema.TypeString,
							Optional:    true,
							Description: "Description in MCP info",
						},
						"logo_url": {
							Type:        schema.TypeString,
							Optional:    true,
							Description: "Logo URL for the MCP server",
						},
						"mcp_server_cost_info": {
							Type:        schema.TypeList,
							Optional:    true,
							MaxItems:    1,
							Description: "Cost information for MCP server tools",
							Elem: &schema.Resource{
								Schema: map[string]*schema.Schema{
									"default_cost_per_query": {
										Type:        schema.TypeFloat,
										Optional:    true,
										Description: "Default cost per query",
									},
									"tool_name_to_cost_per_query": {
										Type:        schema.TypeMap,
										Optional:    true,
										Elem:        &schema.Schema{Type: schema.TypeFloat},
										Description: "Map of tool names to their cost per query",
									},
								},
							},
						},
					},
				},
			},
			// Read-only computed fields
			"server_id": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Unique identifier for the MCP server",
			},
			"created_at": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Timestamp when the server was created",
			},
			"created_by": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "User who created the server",
			},
			"updated_at": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Timestamp when the server was last updated",
			},
			"updated_by": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "User who last updated the server",
			},
			"status": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Current status of the MCP server",
			},
			"last_health_check": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Timestamp of the last health check",
			},
			"health_check_error": {
				Type:        schema.TypeString,
				Computed:    true,
				Description: "Error message from the last health check, if any",
			},
			"auth_profiles": mcpAuthProfilesSchema(),
		},
	}
}
