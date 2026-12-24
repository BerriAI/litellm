package litellm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func skillResponseJSON(name string, version string, description string, enabled bool) string {
	b, _ := json.Marshal(map[string]interface{}{
		"id":          "uuid-" + name,
		"name":        name,
		"version":     version,
		"description": description,
		"source": map[string]string{
			"source": "github",
			"repo":   "org/" + name,
		},
		"author": map[string]string{
			"name":  "LiteLLM Team",
			"email": "team@example.com",
		},
		"homepage":                "https://example.com/" + name,
		"keywords":                []string{"code-review", "ci"},
		"category":                "development",
		"domain":                  "engineering",
		"namespace":               "platform",
		"installation_preference": "auto_install",
		"enabled":                 enabled,
		"created_at":              "2026-01-01T00:00:00Z",
		"updated_at":              "2026-01-02T00:00:00Z",
		"created_by":              "admin",
	})
	return string(b)
}

func TestSkillProviderRegistrationAndSchema(t *testing.T) {
	p := Provider()
	if err := p.InternalValidate(); err != nil {
		t.Fatalf("provider schema validation failed: %v", err)
	}
	if _, ok := p.ResourcesMap["litellm_skill"]; !ok {
		t.Fatal("expected litellm_skill resource to be registered")
	}
	if _, ok := p.DataSourcesMap["litellm_skill"]; !ok {
		t.Fatal("expected litellm_skill data source to be registered")
	}
	if _, ok := p.DataSourcesMap["litellm_skills"]; !ok {
		t.Fatal("expected litellm_skills data source to be registered")
	}
}

func TestResourceLiteLLMSkillCreateEnabled(t *testing.T) {
	var createPayload map[string]interface{}
	disableCalled := false

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Errorf("failed to decode create payload: %v", err)
			}
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","action":"created"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins/my-skill/disable":
			disableCalled = true
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodGet && r.URL.Path == "/claude-code/plugins/my-skill":
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(skillResponseJSON("my-skill", "1.2.0", "Helpful skill", true)))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMSkill().Schema, map[string]interface{}{
		"name":                    "my-skill",
		"version":                 "1.2.0",
		"description":             "Helpful skill",
		"source":                  map[string]interface{}{"source": "github", "repo": "org/my-skill"},
		"author":                  []interface{}{map[string]interface{}{"name": "LiteLLM Team", "email": "team@example.com"}},
		"homepage":                "https://example.com/my-skill",
		"keywords":                []interface{}{"code-review", "ci"},
		"category":                "development",
		"domain":                  "engineering",
		"namespace":               "platform",
		"installation_preference": "auto_install",
		"enabled":                 true,
	})

	if err := resourceLiteLLMSkillCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	if disableCalled {
		t.Error("expected disable endpoint not to be called when enabled is true")
	}
	if d.Id() != "my-skill" {
		t.Fatalf("expected ID 'my-skill', got %q", d.Id())
	}
	if createPayload["name"] != "my-skill" {
		t.Errorf("expected payload name 'my-skill', got %v", createPayload["name"])
	}
	if createPayload["version"] != "1.2.0" {
		t.Errorf("expected payload version '1.2.0', got %v", createPayload["version"])
	}
	if !reflect.DeepEqual(createPayload["source"], map[string]interface{}{"source": "github", "repo": "org/my-skill"}) {
		t.Errorf("unexpected source payload: %v", createPayload["source"])
	}
	if !reflect.DeepEqual(createPayload["author"], map[string]interface{}{"name": "LiteLLM Team", "email": "team@example.com"}) {
		t.Errorf("unexpected author payload: %v", createPayload["author"])
	}
	if !reflect.DeepEqual(createPayload["keywords"], []interface{}{"code-review", "ci"}) {
		t.Errorf("unexpected keywords payload: %v", createPayload["keywords"])
	}
	if createPayload["domain"] != "engineering" || createPayload["namespace"] != "platform" {
		t.Errorf("expected domain='engineering' and namespace='platform', got domain=%v namespace=%v", createPayload["domain"], createPayload["namespace"])
	}
	if d.Get("domain") != "engineering" || d.Get("namespace") != "platform" {
		t.Errorf("expected state domain/namespace populated, got domain=%v namespace=%v", d.Get("domain"), d.Get("namespace"))
	}
	if d.Get("plugin_id") != "uuid-my-skill" {
		t.Errorf("expected plugin_id 'uuid-my-skill', got %v", d.Get("plugin_id"))
	}
	if d.Get("enabled") != true {
		t.Errorf("expected enabled true, got %v", d.Get("enabled"))
	}
	if d.Get("created_by") != "admin" {
		t.Errorf("expected created_by 'admin', got %v", d.Get("created_by"))
	}
}

func TestResourceLiteLLMSkillCreateDisabled(t *testing.T) {
	disableCalled := false

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins":
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","action":"created"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins/disabled-skill/disable":
			disableCalled = true
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","enabled":false}`))
		case r.Method == http.MethodGet && r.URL.Path == "/claude-code/plugins/disabled-skill":
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(skillResponseJSON("disabled-skill", "1.0.0", "Disabled skill", false)))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMSkill().Schema, map[string]interface{}{
		"name":    "disabled-skill",
		"source":  map[string]interface{}{"source": "github", "repo": "org/disabled-skill"},
		"enabled": false,
	})

	if err := resourceLiteLLMSkillCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if !disableCalled {
		t.Fatal("expected disable endpoint to be called when enabled is false")
	}
	if d.Get("enabled") != false {
		t.Errorf("expected enabled false in state, got %v", d.Get("enabled"))
	}
}

func TestResourceLiteLLMSkillCreateDisableFailureRetainsID(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins":
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","action":"created"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins/partial-skill/disable":
			w.WriteHeader(http.StatusInternalServerError)
			w.Write([]byte(`{"detail":"disable failed"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMSkill().Schema, map[string]interface{}{
		"name":    "partial-skill",
		"source":  map[string]interface{}{"source": "github", "repo": "org/partial-skill"},
		"enabled": false,
	})

	err := resourceLiteLLMSkillCreate(d, NewClient(srv.URL, "<API_KEY>", true))
	if err == nil {
		t.Fatal("expected error when disable fails")
	}
	if d.Id() != "partial-skill" {
		t.Fatalf("expected ID 'partial-skill' to be retained on partial failure, got %q", d.Id())
	}
}

func TestResourceLiteLLMSkillReadNotFoundClearsID(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		w.Write([]byte(`{"detail":"not found"}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMSkill().Schema, map[string]interface{}{})
	d.SetId("gone-skill")

	if err := resourceLiteLLMSkillRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("expected nil error on 404, got %v", err)
	}
	if d.Id() != "" {
		t.Errorf("expected ID cleared on 404, got %q", d.Id())
	}
}

func TestResourceLiteLLMSkillReadLegacyStringAuthor(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"id": "uuid-legacy",
			"name": "legacy-skill",
			"version": "1.0.0",
			"source": {"source": "url", "url": "https://example.com/repo.git"},
			"author": "Jane Doe",
			"enabled": true
		}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMSkill().Schema, map[string]interface{}{})
	d.SetId("legacy-skill")

	if err := resourceLiteLLMSkillRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	authors := d.Get("author").([]interface{})
	if len(authors) != 1 {
		t.Fatalf("expected 1 author entry, got %d", len(authors))
	}
	authorMap := authors[0].(map[string]interface{})
	if authorMap["name"] != "Jane Doe" || authorMap["email"] != "" {
		t.Errorf("unexpected decoded legacy author: %v", authorMap)
	}
}

func TestResourceLiteLLMSkillUpdateToggleEnabledOnlySkipsPut(t *testing.T) {
	putCalled := false
	disableCalled := false
	enabledState := true

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPut && r.URL.Path == "/claude-code/plugins/toggle-skill":
			putCalled = true
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins/toggle-skill/disable":
			disableCalled = true
			enabledState = false
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","enabled":false}`))
		case r.Method == http.MethodGet && r.URL.Path == "/claude-code/plugins/toggle-skill":
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(skillResponseJSON("toggle-skill", "1.0.0", "Desc", enabledState)))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	res := resourceLiteLLMSkill()
	priorState := &terraform.InstanceState{
		ID: "toggle-skill",
		Attributes: map[string]string{
			"name":          "toggle-skill",
			"version":       "1.0.0",
			"description":   "Desc",
			"source.%":      "2",
			"source.source": "github",
			"source.repo":   "org/toggle-skill",
			"enabled":       "true",
		},
	}
	diff := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"enabled": {
				Old: "true",
				New: "false",
			},
		},
	}

	newState, err := res.Apply(context.Background(), priorState, diff, NewClient(srv.URL, "<API_KEY>", true))
	if err != nil {
		t.Fatalf("apply update failed: %v", err)
	}
	if putCalled {
		t.Error("expected PUT not to be called when only enabled changes")
	}
	if !disableCalled {
		t.Fatal("expected disable endpoint to be called")
	}
	if newState.Attributes["enabled"] != "false" {
		t.Errorf("expected enabled='false', got %q", newState.Attributes["enabled"])
	}
}

func TestResourceLiteLLMSkillUpdateMetadataOmitsUnchangedVersion(t *testing.T) {
	var putPayload map[string]interface{}
	enableCalled := false
	currentVersion := "1.0.0"
	currentDesc := "Old description"
	currentEnabled := false

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPut && r.URL.Path == "/claude-code/plugins/update-skill":
			if err := json.NewDecoder(r.Body).Decode(&putPayload); err != nil {
				t.Errorf("failed to decode PUT payload: %v", err)
			}
			currentVersion = "1.0.1"
			if desc, ok := putPayload["description"].(string); ok {
				currentDesc = desc
			}
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","action":"updated"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/claude-code/plugins/update-skill/enable":
			enableCalled = true
			currentEnabled = true
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","enabled":true}`))
		case r.Method == http.MethodGet && r.URL.Path == "/claude-code/plugins/update-skill":
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(skillResponseJSON("update-skill", currentVersion, currentDesc, currentEnabled)))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	res := resourceLiteLLMSkill()
	priorState := &terraform.InstanceState{
		ID: "update-skill",
		Attributes: map[string]string{
			"name":          "update-skill",
			"version":       "1.0.0",
			"description":   "Old description",
			"domain":        "engineering",
			"namespace":     "platform",
			"source.%":      "2",
			"source.source": "github",
			"source.repo":   "org/update-skill",
			"enabled":       "false",
		},
	}
	diff := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"description": {
				Old: "Old description",
				New: "New description",
			},
			"enabled": {
				Old: "false",
				New: "true",
			},
		},
	}

	newState, err := res.Apply(context.Background(), priorState, diff, NewClient(srv.URL, "<API_KEY>", true))
	if err != nil {
		t.Fatalf("apply update failed: %v", err)
	}
	if _, hasName := putPayload["name"]; hasName {
		t.Errorf("expected PUT payload not to include name, got %v", putPayload["name"])
	}
	if _, hasVersion := putPayload["version"]; hasVersion {
		t.Errorf("expected PUT payload to omit unchanged version for patch auto-bump, got %v", putPayload["version"])
	}
	if putPayload["description"] != "New description" {
		t.Errorf("expected updated description in PUT payload, got %v", putPayload["description"])
	}
	if putPayload["domain"] != "engineering" || putPayload["namespace"] != "platform" {
		t.Errorf("expected PUT payload to preserve domain and namespace, got domain=%v namespace=%v", putPayload["domain"], putPayload["namespace"])
	}
	if !enableCalled {
		t.Fatal("expected enable endpoint to be called")
	}
	if newState.Attributes["version"] != "1.0.1" {
		t.Errorf("expected auto-bumped version '1.0.1', got %q", newState.Attributes["version"])
	}
	if newState.Attributes["enabled"] != "true" {
		t.Errorf("expected enabled 'true', got %q", newState.Attributes["enabled"])
	}
}

func TestResourceLiteLLMSkillUpdateWithExplicitVersion(t *testing.T) {
	var putPayload map[string]interface{}
	currentVersion := "1.0.0"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPut && r.URL.Path == "/claude-code/plugins/ver-skill":
			if err := json.NewDecoder(r.Body).Decode(&putPayload); err != nil {
				t.Errorf("failed to decode PUT payload: %v", err)
			}
			if v, ok := putPayload["version"].(string); ok {
				currentVersion = v
			}
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success","action":"updated"}`))
		case r.Method == http.MethodGet && r.URL.Path == "/claude-code/plugins/ver-skill":
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(skillResponseJSON("ver-skill", currentVersion, "Desc", true)))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	res := resourceLiteLLMSkill()
	priorState := &terraform.InstanceState{
		ID: "ver-skill",
		Attributes: map[string]string{
			"name":          "ver-skill",
			"version":       "1.0.0",
			"description":   "Desc",
			"source.%":      "2",
			"source.source": "github",
			"source.repo":   "org/ver-skill",
			"enabled":       "true",
		},
	}
	diff := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"version": {
				Old: "1.0.0",
				New: "2.0.0",
			},
		},
	}

	newState, err := res.Apply(context.Background(), priorState, diff, NewClient(srv.URL, "<API_KEY>", true))
	if err != nil {
		t.Fatalf("apply update failed: %v", err)
	}
	if putPayload["version"] != "2.0.0" {
		t.Errorf("expected PUT payload version '2.0.0', got %v", putPayload["version"])
	}
	if newState.Attributes["version"] != "2.0.0" {
		t.Errorf("expected state version '2.0.0', got %q", newState.Attributes["version"])
	}
}

func TestResourceLiteLLMSkillDeleteAndIdempotent404(t *testing.T) {
	deleteCount := 0

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodDelete || r.URL.Path != "/claude-code/plugins/del-skill" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		deleteCount++
		if deleteCount == 1 {
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"status":"success"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "<API_KEY>", true)

	d := schema.TestResourceDataRaw(t, resourceLiteLLMSkill().Schema, map[string]interface{}{})
	d.SetId("del-skill")
	if err := resourceLiteLLMSkillDelete(d, client); err != nil {
		t.Fatalf("first delete failed: %v", err)
	}
	if d.Id() != "" {
		t.Errorf("expected ID cleared after delete, got %q", d.Id())
	}

	d2 := schema.TestResourceDataRaw(t, resourceLiteLLMSkill().Schema, map[string]interface{}{})
	d2.SetId("del-skill")
	if err := resourceLiteLLMSkillDelete(d2, client); err != nil {
		t.Fatalf("expected idempotent 404 delete to succeed, got %v", err)
	}
	if d2.Id() != "" {
		t.Errorf("expected ID cleared after 404 delete, got %q", d2.Id())
	}
}

func TestResourceLiteLLMSkillImportByName(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/claude-code/plugins/imported-skill" {
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(skillResponseJSON("imported-skill", "1.3.0", "Imported", true)))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	res := resourceLiteLLMSkill()
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{})
	d.SetId("imported-skill")

	imported, err := res.Importer.StateContext(context.Background(), d, nil)
	if err != nil {
		t.Fatalf("import failed: %v", err)
	}
	if len(imported) != 1 || imported[0].Id() != "imported-skill" {
		t.Fatalf("unexpected import result: %v", imported)
	}

	if err := resourceLiteLLMSkillRead(imported[0], NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("read after import failed: %v", err)
	}
	if imported[0].Get("name") != "imported-skill" || imported[0].Get("version") != "1.3.0" {
		t.Errorf("expected imported state populated, got name=%v version=%v", imported[0].Get("name"), imported[0].Get("version"))
	}
}

func TestResourceLiteLLMSkillValidation(t *testing.T) {
	res := resourceLiteLLMSkill()

	_, nameErrs := res.Schema["name"].ValidateFunc("Invalid_Name", "name")
	if len(nameErrs) == 0 {
		t.Error("expected validation error for non-kebab-case skill name")
	}
	_, okNameErrs := res.Schema["name"].ValidateFunc("valid-skill-123", "name")
	if len(okNameErrs) != 0 {
		t.Errorf("expected valid kebab-case name to pass, got %v", okNameErrs)
	}

	_, prefErrs := res.Schema["installation_preference"].ValidateFunc("invalid_pref", "installation_preference")
	if len(prefErrs) == 0 {
		t.Error("expected validation error for unknown installation_preference")
	}
}
