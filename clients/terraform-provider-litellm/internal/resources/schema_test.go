package resources

import (
	"context"
	"strings"
	"testing"

	"github.com/hashicorp/terraform-plugin-framework/path"
	"github.com/hashicorp/terraform-plugin-framework/schema/validator"
	"github.com/hashicorp/terraform-plugin-framework/types"

	"github.com/litellm/terraform-provider-litellm/internal/openapispec"
)

func adminDoc(t *testing.T) *openapispec.Doc {
	t.Helper()
	doc, err := openapispec.LoadAdmin()
	if err != nil {
		t.Fatal(err)
	}
	return doc
}

// templates are the OpenAPI paths of the specs whose route depends on attributes.
var templates = map[string]string{
	"membership":                 "/organizations/{id}/members",
	"model_group_fallbacks":      "/model-groups/{id}/fallbacks",
	"model_group_routing_policy": "/model-groups/{id}/routing-policy",
	"model_group_cache_policy":   "/model-groups/{id}/cache-policy",
	"access_group_members":       "/access-groups/{id}/members",
}

func specPaths(s *Spec) (collection, item string) {
	if tmpl, ok := templates[s.TypeName]; ok {
		if s.Singleton {
			return tmpl, tmpl
		}
		return tmpl, tmpl + "/{membership_id}"
	}
	if s.Singleton {
		return s.Path, s.Path
	}
	collection = s.Path
	idParam := "{id}"
	if s.IDAttr != "" {
		idParam = "{" + s.IDAttr + "}"
	}
	return collection, collection + "/" + idParam
}

// Every writable attribute of every resource is a field of the OpenAPI request body of its create
// or update route: the schema cannot drift from the API.
func TestSchemaFieldsMatchOpenAPI(t *testing.T) {
	doc := adminDoc(t)
	for _, s := range Specs() {
		if s.BodyAttr != "" {
			continue
		}
		collection, item := specPaths(s)
		allowed := map[string]bool{}
		if fields, err := doc.RequestFields("POST", collection); err == nil {
			for f := range fields {
				allowed[f] = true
			}
		}
		updateMethod := map[UpdateMode]string{UpdatePatch: "PATCH", UpdatePut: "PUT"}[s.Update]
		if updateMethod != "" {
			fields, err := doc.RequestFields(updateMethod, item)
			if err != nil {
				t.Errorf("%s: %v", s.TypeName, err)
			}
			for f := range fields {
				allowed[f] = true
			}
		}
		for _, f := range s.BodyFields() {
			if !allowed[f] {
				t.Errorf("%s: body field %q is in no OpenAPI request body of %s or %s", s.TypeName, f, collection, item)
			}
		}
	}
}

func TestEveryResourceMapsToAnOpenAPIResource(t *testing.T) {
	doc := adminDoc(t)
	for _, s := range Specs() {
		collection, item := specPaths(s)
		switch {
		case s.Singleton:
			readRoute := collection
			if s.ReadPath != nil {
				readRoute = "/access-groups/{id}"
			}
			if !doc.HasOperation("GET", readRoute) || !doc.HasOperation("PUT", collection) {
				t.Errorf("%s: %s lacks GET or PUT", s.TypeName, collection)
			}
			continue
		case s.ListRead:
			if !doc.HasOperation("GET", collection) {
				t.Errorf("%s: no GET %s", s.TypeName, collection)
			}
		default:
			if !doc.HasOperation("GET", item) {
				t.Errorf("%s: no GET %s", s.TypeName, item)
			}
		}
		if !doc.HasOperation("POST", collection) {
			t.Errorf("%s: no POST %s", s.TypeName, collection)
		}
		switch s.Update {
		case UpdatePatch:
			if !doc.HasOperation("PATCH", item) {
				t.Errorf("%s: no PATCH %s", s.TypeName, item)
			}
		case UpdatePut:
			if !doc.HasOperation("PUT", item) {
				t.Errorf("%s: no PUT %s", s.TypeName, item)
			}
		}
		if s.DeleteVia != "" {
			if !doc.HasOperation("POST", item+s.DeleteVia) {
				t.Errorf("%s: no POST %s", s.TypeName, item+s.DeleteVia)
			}
		} else if !doc.HasOperation("DELETE", item) {
			t.Errorf("%s: no DELETE %s", s.TypeName, item)
		}
		if s.Toggle != nil {
			for _, suffix := range []string{s.Toggle.OnSuffix, s.Toggle.OffSuffix} {
				if !doc.HasOperation("POST", item+suffix) {
					t.Errorf("%s: no POST %s", s.TypeName, item+suffix)
				}
			}
		}
	}
}

func TestSpecsHaveUniqueTypeNamesAndNoActionResources(t *testing.T) {
	seen := map[string]bool{}
	for _, s := range Specs() {
		if seen[s.TypeName] {
			t.Errorf("duplicate %s", s.TypeName)
		}
		seen[s.TypeName] = true
		if strings.Contains(s.TypeName, "member_add") || strings.HasSuffix(s.TypeName, "_block") {
			t.Errorf("%s is an action resource", s.TypeName)
		}
	}
}

func TestMembersBlockReplacesMemberAddActions(t *testing.T) {
	names := []string{}
	for _, a := range membershipSpec.Attrs {
		names = append(names, a.Name)
	}
	if strings.Join(names, ",") != "scope,scope_id,user_id,role" {
		t.Fatalf("membership attributes %v", names)
	}
	if _, ok := teamSpec.Attr("blocked"); !ok {
		t.Fatal("team has no blocked attribute")
	}
}

func TestSecretAttributesAreSensitive(t *testing.T) {
	secretNames := []string{"secret", "payload", "auth_json", "static_headers", "params_json", "config_json", "source_config", "bridge_config"}
	for _, s := range Specs() {
		attrs := Schema(s).Attributes
		for _, a := range s.Attrs {
			for _, marker := range secretNames {
				if strings.Contains(a.Name, marker) && !attrs[a.Name].IsSensitive() {
					t.Errorf("%s.%s may hold a secret and is not Sensitive", s.TypeName, a.Name)
				}
			}
		}
	}
}

func TestCredentialPlaintextNeverAppearsInStateAfterReadOrPlanOutput(t *testing.T) {
	payload := Schema(credentialSpec).Attributes["payload_json"]
	if !payload.IsSensitive() {
		t.Fatal("payload_json is not Sensitive: it would show in plan output")
	}
	vals := Values{"payload_json": Val{Null: true}, "name": Val{Null: true}}
	view := map[string]any{"name": "openai", "payload": map[string]any{"api_key": "sk-live"}, "payload_json": "sk-live"}
	if err := ApplyView(credentialSpec, vals, view); err != nil {
		t.Fatal(err)
	}
	if !vals["payload_json"].Null {
		t.Fatal("a read put the payload into the state")
	}
	if vals["name"].S != "openai" {
		t.Fatal("a read did not fill the name")
	}
}

func TestDeploymentRejectsInlineCredentialPlaintext(t *testing.T) {
	for _, a := range deploymentSpec.Attrs {
		for _, bad := range []string{"api_key", "password", "secret", "token"} {
			if strings.Contains(a.Name, bad) {
				t.Errorf("attribute %q accepts a credential inline", a.Name)
			}
		}
	}
	validate := func(text string) bool {
		resp := &validator.StringResponse{}
		jsonObject{rejectSecrets: true}.ValidateString(context.Background(), validator.StringRequest{
			Path:        path.Root("params_json"),
			ConfigValue: types.StringValue(text),
		}, resp)
		return resp.Diagnostics.HasError()
	}
	for _, bad := range []string{`{"api_key":"sk-1"}`, `{"nested":{"Password":"x"}}`, `{"list":[{"client_secret":"x"}]}`, `{"authorization":"Bearer x"}`} {
		if !validate(bad) {
			t.Errorf("%s accepted", bad)
		}
	}
	for _, good := range []string{`{"max_tokens":100}`, `{"credential_id":"c1"}`, `{"temperature":0.2}`} {
		if validate(good) {
			t.Errorf("%s refused", good)
		}
	}
	if !validate(`[1]`) || !validate(`not json`) {
		t.Error("a non-object was accepted")
	}
	attrs := Schema(deploymentSpec).Attributes
	if _, ok := attrs["credential_id"]; !ok {
		t.Fatal("deployment has no credential_id reference")
	}
}

func TestGrantReadsTheGranteeFromTheNestedView(t *testing.T) {
	vals := Values{}
	for _, a := range grantSpec.AllAttrs() {
		vals[a.Name] = Val{Unknown: true}
	}
	view := map[string]any{"id": "g1", "resource_id": "mg1", "resource_kind": "model_group", "grantee": map[string]any{"kind": "team", "id": "t1"}}
	if err := ApplyView(grantSpec, vals, view); err != nil {
		t.Fatal(err)
	}
	if vals["model_group_id"].S != "mg1" || vals["grantee_kind"].S != "team" || vals["grantee_id"].S != "t1" {
		t.Fatalf("%+v", vals)
	}
}

func TestEverySchemaBuildsAndHasIDAndVersion(t *testing.T) {
	for _, s := range Specs() {
		attrs := Schema(s).Attributes
		for _, name := range []string{"id", "version"} {
			a, ok := attrs[name]
			if !ok || !a.IsComputed() || a.IsRequired() {
				t.Errorf("%s: %s must be a computed attribute", s.TypeName, name)
			}
		}
		for _, a := range s.Attrs {
			if _, ok := attrs[a.Name]; !ok {
				t.Errorf("%s: attribute %s missing", s.TypeName, a.Name)
			}
		}
	}
}
