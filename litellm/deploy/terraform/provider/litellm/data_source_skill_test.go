package litellm

import (
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
)

func TestDataSourceLiteLLMSkillRead(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/claude-code/plugins/code-reviewer" {
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(skillResponseJSON("code-reviewer", "1.4.0", "Reviews PRs", true)))
			return
		}
		t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, dataSourceLiteLLMSkill().Schema, map[string]interface{}{
		"name": "code-reviewer",
	})

	if err := dataSourceLiteLLMSkillRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("data source read failed: %v", err)
	}
	if d.Id() != "code-reviewer" {
		t.Fatalf("expected ID 'code-reviewer', got %q", d.Id())
	}
	if d.Get("plugin_id") != "uuid-code-reviewer" {
		t.Errorf("expected plugin_id 'uuid-code-reviewer', got %v", d.Get("plugin_id"))
	}
	if d.Get("version") != "1.4.0" {
		t.Errorf("expected version '1.4.0', got %v", d.Get("version"))
	}
	if d.Get("description") != "Reviews PRs" {
		t.Errorf("expected description 'Reviews PRs', got %v", d.Get("description"))
	}
	if d.Get("enabled") != true {
		t.Errorf("expected enabled true, got %v", d.Get("enabled"))
	}
	if d.Get("domain") != "engineering" || d.Get("namespace") != "platform" {
		t.Errorf("expected domain='engineering' and namespace='platform', got domain=%v namespace=%v", d.Get("domain"), d.Get("namespace"))
	}
}

func TestDataSourceLiteLLMSkillNotFound(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		w.Write([]byte(`{"detail":"not found"}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, dataSourceLiteLLMSkill().Schema, map[string]interface{}{
		"name": "missing-skill",
	})

	if err := dataSourceLiteLLMSkillRead(d, NewClient(srv.URL, "<API_KEY>", true)); err == nil {
		t.Fatal("expected error for missing skill, got nil")
	}
}

func TestDataSourceLiteLLMSkillsReadAll(t *testing.T) {
	var seenQuery string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/claude-code/plugins" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		seenQuery = r.URL.RawQuery
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{
			"plugins": [
				{
					"id": "uuid-1",
					"name": "skill-one",
					"version": "1.0.0",
					"description": "First skill",
					"source": {"source": "github", "repo": "org/skill-one"},
					"author": {"name": "Alice", "email": "alice@example.com"},
					"homepage": "https://example.com/1",
					"keywords": ["alpha"],
					"category": "ops",
					"domain": "infra",
					"namespace": "core",
					"installation_preference": "available",
					"enabled": true,
					"created_at": "2026-01-01T00:00:00Z",
					"updated_at": "2026-01-02T00:00:00Z",
					"created_by": "admin",
					"download_count": 42
				},
				{
					"id": "uuid-2",
					"name": "skill-two",
					"version": "2.1.0",
					"description": "Second skill",
					"source": {"source": "url", "url": "https://example.com/skill-two.git"},
					"enabled": false,
					"download_count": 7
				}
			],
			"count": 2
		}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, dataSourceLiteLLMSkills().Schema, map[string]interface{}{})
	if err := dataSourceLiteLLMSkillsRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("plural data source read failed: %v", err)
	}
	if seenQuery != "" {
		t.Errorf("expected empty query string when enabled_only is false, got %q", seenQuery)
	}
	if !reflect.DeepEqual(d.Get("ids"), []interface{}{"skill-one", "skill-two"}) {
		t.Errorf("unexpected ids: %v", d.Get("ids"))
	}
	skills := d.Get("skills").([]interface{})
	if len(skills) != 2 {
		t.Fatalf("expected 2 skills, got %d", len(skills))
	}
	first := skills[0].(map[string]interface{})
	if first["name"] != "skill-one" || first["download_count"] != 42 || first["enabled"] != true || first["domain"] != "infra" || first["namespace"] != "core" {
		t.Errorf("unexpected first skill: %v", first)
	}
	second := skills[1].(map[string]interface{})
	if second["name"] != "skill-two" || second["enabled"] != false {
		t.Errorf("unexpected second skill: %v", second)
	}
}

func TestDataSourceLiteLLMSkillsReadEnabledOnly(t *testing.T) {
	var seenQuery string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenQuery = r.URL.RawQuery
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"plugins": [], "count": 0}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, dataSourceLiteLLMSkills().Schema, map[string]interface{}{
		"enabled_only": true,
	})
	if err := dataSourceLiteLLMSkillsRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("plural data source read failed: %v", err)
	}
	if seenQuery != "enabled_only=true" {
		t.Errorf("expected query 'enabled_only=true', got %q", seenQuery)
	}
}
