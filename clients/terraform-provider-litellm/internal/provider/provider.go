// Package provider is the Terraform provider of the LiteLLM gateway management API.
package provider

import (
	"context"
	"os"

	"github.com/hashicorp/terraform-plugin-framework/datasource"
	"github.com/hashicorp/terraform-plugin-framework/provider"
	"github.com/hashicorp/terraform-plugin-framework/provider/schema"
	"github.com/hashicorp/terraform-plugin-framework/resource"
	"github.com/hashicorp/terraform-plugin-framework/schema/validator"
	"github.com/hashicorp/terraform-plugin-framework/types"

	"github.com/litellm/terraform-provider-litellm/internal/client"
	"github.com/litellm/terraform-provider-litellm/internal/datasources"
	"github.com/litellm/terraform-provider-litellm/internal/resources"
)

// ProtocolVersion is the plugin protocol the provider serves (`providerserver.NewProtocol6`, see
// main.go) and the value `terraform-registry-manifest.json` must declare. Checked 2026-12-02 against
// terraform-plugin-framework v1.19.0, whose providerserver serves protocol 6.
const ProtocolVersion = "6.0"

// APIKeyVariable is the one environment variable the provider reads: the fallback of `api_key`.
const APIKeyVariable = "LITELLM_API_KEY"

var _ provider.Provider = (*litellm)(nil)

type litellm struct{ version string }

// New returns the provider constructor for `providerserver`.
func New(version string) func() provider.Provider {
	return func() provider.Provider { return &litellm{version: version} }
}

type config struct {
	Endpoint     types.String `tfsdk:"endpoint"`
	APIKey       types.String `tfsdk:"api_key"`
	CABundleFile types.String `tfsdk:"ca_bundle_file"`
}

type endpointValidator struct{}

func (endpointValidator) Description(context.Context) string {
	return "https://host[:port], or http:// on a loopback IP literal"
}

func (v endpointValidator) MarkdownDescription(ctx context.Context) string { return v.Description(ctx) }

func (endpointValidator) ValidateString(_ context.Context, req validator.StringRequest, resp *validator.StringResponse) {
	if req.ConfigValue.IsNull() || req.ConfigValue.IsUnknown() {
		return
	}
	if _, err := client.ValidateEndpoint(req.ConfigValue.ValueString()); err != nil {
		resp.Diagnostics.AddAttributeError(req.Path, "Invalid endpoint", err.Error())
	}
}

func (p *litellm) Metadata(_ context.Context, _ provider.MetadataRequest, resp *provider.MetadataResponse) {
	resp.TypeName = "litellm"
	resp.Version = p.version
}

// Schema has no attribute that turns certificate verification off: the CA bundle only adds trust.
func (p *litellm) Schema(_ context.Context, _ provider.SchemaRequest, resp *provider.SchemaResponse) {
	resp.Schema = schema.Schema{
		Description: "Manages a LiteLLM gateway through its /admin/v1 management API.",
		Attributes: map[string]schema.Attribute{
			"endpoint": schema.StringAttribute{
				Required:    true,
				Description: "The gateway's base URL: https://host[:port], or http:// on a loopback IP literal.",
				Validators:  []validator.String{endpointValidator{}},
			},
			"api_key": schema.StringAttribute{
				Optional:    true,
				Sensitive:   true,
				Description: "A ServiceAccount key with the admin:write scope. Falls back to the " + APIKeyVariable + " environment variable.",
			},
			"ca_bundle_file": schema.StringAttribute{
				Optional:    true,
				Description: "A PEM file of certificate authorities added to the system trust store.",
			},
		},
	}
}

func (p *litellm) Configure(ctx context.Context, req provider.ConfigureRequest, resp *provider.ConfigureResponse) {
	var cfg config
	resp.Diagnostics.Append(req.Config.Get(ctx, &cfg)...)
	if resp.Diagnostics.HasError() {
		return
	}
	if cfg.Endpoint.IsUnknown() || cfg.APIKey.IsUnknown() || cfg.CABundleFile.IsUnknown() {
		resp.Diagnostics.AddError("Provider configuration not known", "endpoint, api_key and ca_bundle_file must be known when the provider is configured")
		return
	}
	apiKey := cfg.APIKey.ValueString()
	if cfg.APIKey.IsNull() {
		apiKey = os.Getenv(APIKeyVariable)
	}
	if apiKey == "" {
		resp.Diagnostics.AddError("Missing api_key", "set api_key in the provider block or the "+APIKeyVariable+" environment variable")
		return
	}
	c, err := client.New(cfg.Endpoint.ValueString(), apiKey, cfg.CABundleFile.ValueString())
	if err != nil {
		resp.Diagnostics.AddError("Invalid provider configuration", err.Error())
		return
	}
	resp.ResourceData = c
	resp.DataSourceData = c
}

func (p *litellm) Resources(context.Context) []func() resource.Resource { return resources.All() }

func (p *litellm) DataSources(context.Context) []func() datasource.DataSource {
	return datasources.All()
}
