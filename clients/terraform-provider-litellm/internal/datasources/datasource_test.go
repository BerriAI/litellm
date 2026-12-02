package datasources

import (
	"context"
	"strings"
	"testing"

	"github.com/litellm/terraform-provider-litellm/internal/client"
	"github.com/litellm/terraform-provider-litellm/internal/fakegateway"
	"github.com/litellm/terraform-provider-litellm/internal/openapispec"
	"github.com/litellm/terraform-provider-litellm/internal/resources"
)

func spec(t *testing.T, name string) *resources.Spec {
	t.Helper()
	s, ok := resources.SpecByName(name)
	if !ok {
		t.Fatalf("no spec %s", name)
	}
	return s
}

func TestDataSourceReadsByNameAndFailsClearlyWhenAmbiguous(t *testing.T) {
	g := fakegateway.New()
	defer g.Close()
	g.Put("teams", "t1", map[string]any{"name": "core", "org_id": "o1"})
	g.Put("teams", "t2", map[string]any{"name": "data", "org_id": "o1"})
	g.Put("teams", "t3", map[string]any{"name": "data", "org_id": "o2"})
	c, err := client.New(g.URL(), "test-key", "")
	if err != nil {
		t.Fatal(err)
	}
	teams := spec(t, "team")
	ctx := context.Background()

	view, err := lookup(ctx, c, teams, "", "core")
	if err != nil || view["id"] != "t1" {
		t.Fatalf("view %v err %v", view, err)
	}
	view, err = lookup(ctx, c, teams, "t2", "")
	if err != nil || view["name"] != "data" {
		t.Fatalf("view %v err %v", view, err)
	}
	if _, err := lookup(ctx, c, teams, "", "data"); err == nil || !strings.Contains(err.Error(), "2 team resources are named") || !strings.Contains(err.Error(), "select one by id") {
		t.Fatalf("ambiguous name: %v", err)
	}
	if _, err := lookup(ctx, c, teams, "", "missing"); err == nil || !strings.Contains(err.Error(), "no team is named") {
		t.Fatalf("unknown name: %v", err)
	}
}

func TestDataSourceSchemaSelectsByIDOrNameAndHasNoSecretAttributes(t *testing.T) {
	credential := Schema(spec(t, "credential"))
	if _, ok := credential.Attributes["payload_json"]; ok {
		t.Fatal("the credential data source exposes the payload")
	}
	for _, name := range Names {
		attrs := Schema(spec(t, name)).Attributes
		for _, selector := range []string{"id", "name"} {
			a, ok := attrs[selector]
			if !ok || !a.IsOptional() || !a.IsComputed() {
				t.Errorf("%s.%s must be optional and computed", name, selector)
			}
		}
		for attrName, a := range attrs {
			if attrName != "id" && attrName != "name" && (a.IsOptional() || a.IsRequired()) {
				t.Errorf("%s.%s must be computed only", name, attrName)
			}
		}
	}
	if len(All()) != len(Names) {
		t.Fatalf("%d data sources for %d names", len(All()), len(Names))
	}
}

func TestVectorStoreDataSourceMapsToTheListAndReadRoutes(t *testing.T) {
	// The routes come from feature/vector-prompts: this passes once that branch is merged and
	// console/openapi/admin.json is regenerated.
	doc, err := openapispec.LoadAdmin()
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"/vector-stores", "/vector-stores/{id}"} {
		if !doc.HasOperation("GET", p) {
			t.Errorf("no GET %s in console/openapi/admin.json", p)
		}
	}
	attrs := Schema(spec(t, "vector_store")).Attributes
	for name, a := range attrs {
		if a.IsRequired() || (a.IsOptional() && name != "id" && name != "name") {
			t.Errorf("%s must be computed", name)
		}
	}
}
