package provider

import (
	"context"
	"encoding/json"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/hashicorp/terraform-plugin-framework/datasource"
	"github.com/hashicorp/terraform-plugin-framework/path"
	fwprovider "github.com/hashicorp/terraform-plugin-framework/provider"
	"github.com/hashicorp/terraform-plugin-framework/resource"
	"github.com/hashicorp/terraform-plugin-framework/schema/validator"
	"github.com/hashicorp/terraform-plugin-framework/types"

	"github.com/litellm/terraform-provider-litellm/internal/openapispec"
	"github.com/litellm/terraform-provider-litellm/internal/resources"
)

func providerSchema(t *testing.T) fwprovider.SchemaResponse {
	t.Helper()
	var resp fwprovider.SchemaResponse
	New("test")().Schema(context.Background(), fwprovider.SchemaRequest{}, &resp)
	if resp.Diagnostics.HasError() {
		t.Fatal(resp.Diagnostics)
	}
	return resp
}

func TestProviderRejectsInsecureEndpointAndExposesNoInsecureAttribute(t *testing.T) {
	schema := providerSchema(t).Schema
	var names []string
	for name := range schema.Attributes {
		names = append(names, name)
		for _, forbidden := range []string{"insecure", "skip", "verify", "tls"} {
			if strings.Contains(name, forbidden) {
				t.Errorf("attribute %q can weaken the connection", name)
			}
		}
	}
	sort.Strings(names)
	if strings.Join(names, ",") != "api_key,ca_bundle_file,endpoint" {
		t.Fatalf("attributes %v", names)
	}
	if !schema.Attributes["api_key"].IsSensitive() || !schema.Attributes["endpoint"].IsRequired() {
		t.Fatal("api_key must be sensitive and endpoint required")
	}
	check := func(endpoint string) bool {
		resp := &validator.StringResponse{}
		endpointValidator{}.ValidateString(context.Background(), validator.StringRequest{
			Path: path.Root("endpoint"), ConfigValue: types.StringValue(endpoint),
		}, resp)
		return resp.Diagnostics.HasError()
	}
	for _, bad := range []string{"http://gateway.example.com", "http://localhost:4000", "ftp://gateway.example.com", "https://user:pw@gateway.example.com", "https://gateway.example.com/x"} {
		if !check(bad) {
			t.Errorf("%q accepted", bad)
		}
	}
	for _, good := range []string{"https://gateway.example.com", "http://127.0.0.1:4000"} {
		if check(good) {
			t.Errorf("%q refused", good)
		}
	}
}

func TestManifestDeclaresProtocolVersion6(t *testing.T) {
	data, err := os.ReadFile("../../terraform-registry-manifest.json")
	if err != nil {
		t.Fatal(err)
	}
	var manifest struct {
		Version  int `json:"version"`
		Metadata struct {
			ProtocolVersions []string `json:"protocol_versions"`
		} `json:"metadata"`
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.Version != 1 || len(manifest.Metadata.ProtocolVersions) != 1 || manifest.Metadata.ProtocolVersions[0] != ProtocolVersion || ProtocolVersion != "6.0" {
		t.Fatalf("manifest %+v, provider serves %s", manifest, ProtocolVersion)
	}
}

func resourceNames(t *testing.T) []string {
	t.Helper()
	var names []string
	for _, build := range New("test")().Resources(context.Background()) {
		var resp resource.MetadataResponse
		build().Metadata(context.Background(), resource.MetadataRequest{ProviderTypeName: "litellm"}, &resp)
		names = append(names, resp.TypeName)
	}
	return names
}

// The names the provider declares are the specs' names, and each spec maps to a route of the OpenAPI
// document (checked route by route in the resources package): no resource without a route.
func TestEveryResourceAndDataSourceMapsToAnOpenAPIResource(t *testing.T) {
	doc, err := openapispec.LoadAdmin()
	if err != nil {
		t.Fatal(err)
	}
	declared := map[string]bool{}
	for _, name := range resourceNames(t) {
		declared[name] = true
	}
	if len(declared) != len(resources.Specs()) {
		t.Fatalf("%d resources declared for %d specs", len(declared), len(resources.Specs()))
	}
	for _, spec := range resources.Specs() {
		if !declared["litellm_"+spec.TypeName] {
			t.Errorf("litellm_%s is not declared", spec.TypeName)
		}
		route := spec.Path
		if spec.Collection != nil {
			route = "/organizations/{id}/members"
		}
		if !doc.HasOperation("POST", route) && !spec.Singleton {
			t.Errorf("litellm_%s has no route %s", spec.TypeName, route)
		}
	}
	for _, build := range New("test")().DataSources(context.Background()) {
		var resp datasource.MetadataResponse
		build().Metadata(context.Background(), datasource.MetadataRequest{ProviderTypeName: "litellm"}, &resp)
		if _, dataOnly := dataOnlyNames[strings.TrimPrefix(resp.TypeName, "litellm_")]; !declared[resp.TypeName] && !dataOnly {
			t.Errorf("data source %s has no resource behind it", resp.TypeName)
		}
	}
}

// Data sources that read a view without a resource (the admin API has no create for it).
var dataOnlyNames = map[string]bool{"vector_store": true}
