package litellm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/google/uuid"
	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func newTeamTestServer(t *testing.T, captured *map[string]interface{}, infoBody string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case endpointTeamNew, endpointTeamUpdate:
			body, _ := io.ReadAll(r.Body)
			json.Unmarshal(body, captured)
			w.Write([]byte(`{}`))
		case endpointTeamInfo:
			w.Write([]byte(infoBody))
		case endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
}

const teamInfoWithSoftBudget = `{
  "team_id": "team-1",
  "team_info": {
    "team_id": "team-1",
    "team_alias": "insights",
    "max_budget": 750.0,
    "soft_budget": 600.0,
    "models": ["claude-haiku-4-5"],
    "metadata": {
      "department": "customer-insights",
      "tags": ["team:customer-insights", "environment:production"],
      "soft_budget_alerting_emails": ["finops@example.com"],
      "team_member_budget_id": "budget-1"
    }
  },
  "keys": [],
  "team_memberships": []
}`

func TestTeamCreateSendsSoftBudgetTagsAndAlertEmails(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, teamInfoWithSoftBudget)
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, ResourceLiteLLMTeam().Schema, map[string]interface{}{
		"team_alias":                  "insights",
		"max_budget":                  750.0,
		"soft_budget":                 600.0,
		"tags":                        []interface{}{"team:customer-insights", "environment:production"},
		"soft_budget_alerting_emails": []interface{}{"finops@example.com"},
		"metadata":                    map[string]interface{}{"department": "customer-insights"},
	})

	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	if got := captured["soft_budget"]; got != 600.0 {
		t.Fatalf("payload soft_budget = %v, want 600", got)
	}
	wantTags := []interface{}{"team:customer-insights", "environment:production"}
	if got := captured["tags"]; !reflect.DeepEqual(got, wantTags) {
		t.Fatalf("payload tags = %v, want %v", got, wantTags)
	}
	wantMetadata := map[string]interface{}{
		"department":                  "customer-insights",
		"soft_budget_alerting_emails": []interface{}{"finops@example.com"},
	}
	if got := captured["metadata"]; !reflect.DeepEqual(got, wantMetadata) {
		t.Fatalf("payload metadata = %v, want %v", got, wantMetadata)
	}
}

func TestTeamBudgetLimitsLifecycle(t *testing.T) {
	var captured map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case endpointTeamNew, endpointTeamUpdate:
			var payload map[string]interface{}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Errorf("decode team payload: %v", err)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			captured = payload
			w.Write([]byte(`{}`))
		case endpointTeamInfo:
			windows, _ := captured["budget_limits"].([]interface{})
			serverWindows := make([]map[string]interface{}, 0, len(windows))
			for _, window := range windows {
				fields := window.(map[string]interface{})
				serverWindows = append(serverWindows, map[string]interface{}{
					"budget_duration": fields["budget_duration"],
					"max_budget":      fields["max_budget"],
					"reset_at":        "2026-01-08T00:00:00Z",
				})
			}
			if err := json.NewEncoder(w).Encode(map[string]interface{}{
				"team_id": "team-1",
				"team_info": map[string]interface{}{
					"team_id": "team-1", "team_alias": "insights", "budget_limits": serverWindows,
				},
			}); err != nil {
				t.Errorf("encode team info: %v", err)
			}
		case endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	res := ResourceLiteLLMTeam()
	first := map[string]interface{}{"budget_duration": "1d", "max_budget": 0.0}
	second := map[string]interface{}{"budget_duration": "7d", "max_budget": 25.5}
	configured := []interface{}{first, second}
	config := func(windows ...interface{}) map[string]interface{} {
		raw := map[string]interface{}{"team_id": "team-1", "team_alias": "insights"}
		if len(windows) > 0 {
			raw["budget_limits"] = windows
		}
		return raw
	}
	plan := func(d *schema.ResourceData, raw map[string]interface{}) *terraform.InstanceDiff {
		t.Helper()
		diff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(raw), nil)
		if err != nil {
			t.Fatalf("diff failed: %v", err)
		}
		return diff
	}
	refresh := func(d *schema.ResourceData, raw map[string]interface{}, want []interface{}) {
		t.Helper()
		if err := resourceLiteLLMTeamRead(d, client); err != nil {
			t.Fatalf("read failed: %v", err)
		}
		if got := d.Get("budget_limits"); !reflect.DeepEqual(got, want) {
			t.Fatalf("refreshed budget_limits = %#v, want %#v", got, want)
		}
		if diff := plan(d, raw); diff != nil && !diff.Empty() {
			t.Fatalf("expected no diff after refresh, got %v", diff)
		}
	}
	update := func(d *schema.ResourceData, raw map[string]interface{}, want []interface{}) {
		t.Helper()
		diff := plan(d, raw)
		if diff == nil || diff.Empty() {
			t.Fatal("expected a budget window change")
		}
		next, err := schema.InternalMap(res.Schema).Data(d.State(), diff)
		if err != nil {
			t.Fatalf("data failed: %v", err)
		}
		if err := resourceLiteLLMTeamUpdate(next, client); err != nil {
			t.Fatalf("update failed: %v", err)
		}
		if got := captured["budget_limits"]; !reflect.DeepEqual(got, want) {
			t.Fatalf("update budget_limits = %#v, want %#v", got, want)
		}
		refresh(next, raw, want)
	}

	d := newTeamResourceData(t, config(configured...))
	if err := resourceLiteLLMTeamCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if got := captured["budget_limits"]; !reflect.DeepEqual(got, configured) {
		t.Fatalf("create budget_limits = %#v, want %#v", got, configured)
	}

	drifted := newTeamResourceData(t, config())
	drifted.SetId("team-1")
	refresh(drifted, config(configured...), configured)

	changed := []interface{}{map[string]interface{}{"budget_duration": "1d", "max_budget": 10.0}, second}
	update(drifted, config(changed...), changed)
	clearedConfig := config()
	clearedConfig["clear_fields"] = []interface{}{"budget_limits"}
	update(drifted, clearedConfig, []interface{}{})
}

func TestTeamBatchAllocationsAndMCPRankingRoundTrip(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id":"example",
		"team_info":{
			"team_id":"example",
			"metadata":{"model_batch_enqueued_token_limit":{"example-model":1000}},
			"object_permission":{"mcp_tool_search_ranking":"embedding","mcp_tool_search_embedding_model":"example-embedding"}
		}
	}`)
	defer srv.Close()
	d := schema.TestResourceDataRaw(t, ResourceLiteLLMTeam().Schema, map[string]interface{}{
		"team_id": "example", "team_alias": "example",
		"model_batch_enqueued_token_limit": map[string]interface{}{"example-model": 2000},
		"mcp_tool_search_ranking":          "embedding", "mcp_tool_search_embedding_model": "example-embedding",
	})
	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatal(err)
	}
	metadata, _ := captured["metadata"].(map[string]interface{})
	allocations, _ := metadata["model_batch_enqueued_token_limit"].(map[string]interface{})
	if allocations["example-model"] != float64(2000) {
		t.Fatalf("batch allocations payload = %#v", metadata)
	}
	permission, _ := captured["object_permission"].(map[string]interface{})
	if permission["mcp_tool_search_ranking"] != "embedding" || permission["mcp_tool_search_embedding_model"] != "example-embedding" {
		t.Fatalf("MCP tool search payload = %#v", permission)
	}
	if got := d.Get("model_batch_enqueued_token_limit").(map[string]interface{})["example-model"]; got != 1000 {
		t.Fatalf("batch allocation in state = %v", got)
	}
	if got := d.Get("mcp_tool_search_embedding_model"); got != "example-embedding" {
		t.Fatalf("MCP embedding model in state = %v", got)
	}
}

func TestTeamAndProjectPlansPreserveOrExplicitlyClearBatchAllocations(t *testing.T) {
	for _, tc := range []struct {
		name           string
		res            *schema.Resource
		config         map[string]interface{}
		patchSupported bool
	}{
		{"team", ResourceLiteLLMTeam(), map[string]interface{}{"team_alias": "example", "metadata": map[string]interface{}{"owner": "example"}}, true},
		{"team_legacy_fallback", ResourceLiteLLMTeam(), map[string]interface{}{"team_alias": "example", "metadata": map[string]interface{}{"owner": "example"}}, false},
		{"project", resourceLiteLLMProject(), map[string]interface{}{"team_id": "example", "metadata": map[string]interface{}{"owner": "example"}}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := schema.TestResourceDataRaw(t, tc.res.Schema, tc.config)
			d.SetId("example")
			if err := d.Set(batchTokenAllocations, map[string]int{"example-model": 1000}); err != nil {
				t.Fatal(err)
			}
			state := d.State()
			for _, clear := range []bool{false, true} {
				if clear {
					tc.config[batchTokenAllocations] = map[string]interface{}{}
				}
				diff, err := tc.res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(tc.config), nil)
				if err != nil {
					t.Fatal(err)
				}
				planned, err := schema.InternalMap(tc.res.Schema).Data(state, diff)
				if err != nil {
					t.Fatal(err)
				}
				var captured map[string]interface{}
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == http.MethodPatch && r.URL.Path == "/team/example":
						if !tc.patchSupported {
							w.WriteHeader(http.StatusNotFound)
							return
						}
						if err := json.NewDecoder(r.Body).Decode(&captured); err != nil {
							t.Errorf("decode patch payload: %v", err)
						}
						w.Write([]byte(`{}`))
					case r.URL.Path == endpointTeamInfo:
						w.Write([]byte(`{"team_info":{"team_id":"example","metadata":{"model_batch_enqueued_token_limit":{"example-model":1000}}}}`))
					case r.URL.Path == endpointProjectInfo:
						w.Write([]byte(`{"project_id":"example","metadata":{"model_batch_enqueued_token_limit":{"example-model":1000}}}`))
					case r.URL.Path == endpointTeamUpdate || r.URL.Path == endpointProjectUpdate:
						if err := json.NewDecoder(r.Body).Decode(&captured); err != nil {
							t.Errorf("decode update payload: %v", err)
						}
						w.Write([]byte(`{}`))
					case r.URL.Path == endpointTeamPermissionsList:
						w.Write([]byte(`{}`))
					default:
						t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
						w.WriteHeader(http.StatusNotFound)
					}
				}))
				err = tc.res.Update(planned, NewClient(srv.URL, "<API_KEY>", true))
				srv.Close()
				if err != nil {
					t.Fatal(err)
				}
				metadata, _ := captured["metadata"].(map[string]interface{})
				if tc.patchSupported && !clear {
					if got, present := metadata[batchTokenAllocations]; present {
						t.Errorf("PATCH without change sent allocation payload = %#v, want omitted", got)
					}
					continue
				}
				if tc.patchSupported && clear {
					got, present := metadata[batchTokenAllocations]
					if !present || got != nil {
						t.Errorf("PATCH explicit clear sent allocation payload present=%v val=%#v, want nil", present, got)
					}
					continue
				}
				want := map[string]interface{}{"example-model": float64(1000)}
				if clear {
					want = map[string]interface{}{}
				}
				if got := metadata[batchTokenAllocations]; !reflect.DeepEqual(got, want) {
					t.Errorf("explicit clear = %v, allocation payload = %#v, want %#v", clear, got, want)
				}
			}
		})
	}

	t.Run("team_patch_removes_deleted_model_key_with_null", func(t *testing.T) {
		res := ResourceLiteLLMTeam()
		d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
			"team_alias": "example",
			"metadata":   map[string]interface{}{"owner": "example"},
		})
		d.SetId("example")
		if err := d.Set(batchTokenAllocations, map[string]int{"model-a": 1000, "model-b": 2000}); err != nil {
			t.Fatal(err)
		}
		state := d.State()
		diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(map[string]interface{}{
			"team_alias":          "example",
			"metadata":            map[string]interface{}{"owner": "example"},
			batchTokenAllocations: map[string]interface{}{"model-a": 500},
		}), nil)
		if err != nil {
			t.Fatal(err)
		}
		planned, err := schema.InternalMap(res.Schema).Data(state, diff)
		if err != nil {
			t.Fatal(err)
		}
		patch := buildTeamMetadataPatch(planned)
		got, ok := patch[batchTokenAllocations].(map[string]interface{})
		if !ok {
			t.Fatalf("expected nested patch map, got %#v", patch[batchTokenAllocations])
		}
		if got["model-a"] != 500 {
			t.Errorf("model-a = %#v, want 500", got["model-a"])
		}
		if val, present := got["model-b"]; !present || val != nil {
			t.Errorf("model-b present=%v val=%#v, want explicit nil to delete via merge patch", present, val)
		}
	})
}

func TestTeamCreateSendsConfiguredTeamID(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"platform-team","team_info":{"team_id":"platform-team","team_alias":"platform"},"keys":[],"team_memberships":[]}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_id":    "platform-team",
		"team_alias": "platform",
	})

	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	if got := captured["team_id"]; got != "platform-team" {
		t.Fatalf("payload team_id = %v, want platform-team", got)
	}
	if got := d.Id(); got != "platform-team" {
		t.Fatalf("resource id = %q, want platform-team", got)
	}
	if got := d.Get("team_id"); got != "platform-team" {
		t.Fatalf("state team_id = %v, want platform-team", got)
	}
}

func TestTeamCreateGeneratesTeamIDWhenUnset(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"x","team_info":{"team_alias":"eng"},"keys":[],"team_memberships":[]}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{"team_alias": "eng"})

	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	sent, _ := captured["team_id"].(string)
	if _, err := uuid.Parse(sent); err != nil {
		t.Fatalf("payload team_id = %q, want a generated UUID: %v", sent, err)
	}
	if d.Id() != sent || d.Get("team_id") != sent {
		t.Fatalf("id = %q, state team_id = %v, want both to equal the sent id %q", d.Id(), d.Get("team_id"), sent)
	}
}

func TestTeamReadSetsTeamIDFromResourceID(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"imported-team","team_info":{"team_id":"imported-team","team_alias":"imported"},"keys":[],"team_memberships":[]}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{})
	d.SetId("imported-team")

	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if got := d.Get("team_id"); got != "imported-team" {
		t.Fatalf("team_id = %v, want imported-team", got)
	}
}

func TestTeamIDChangeForcesReplacement(t *testing.T) {
	res := ResourceLiteLLMTeam()
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_id":    "old-team",
		"team_alias": "eng",
	})
	priorData.SetId("old-team")
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_id":    "new-team",
		"team_alias": "eng",
	})
	diff, err := res.Diff(context.Background(), priorData.State(), config, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	if diff == nil || !diff.RequiresNew() {
		t.Fatalf("changing team_id must force replacement, diff = %+v", diff)
	}
}

func TestTeamReadMapsTeamInfoEnvelope(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, teamInfoWithSoftBudget)
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, ResourceLiteLLMTeam().Schema, map[string]interface{}{
		"metadata": map[string]interface{}{"department": "customer-insights"},
	})
	d.SetId("team-1")

	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}

	if got := d.Get("team_alias"); got != "insights" {
		t.Fatalf("team_alias = %v, want insights", got)
	}
	if got := d.Get("soft_budget"); got != 600.0 {
		t.Fatalf("soft_budget = %v, want 600", got)
	}
	if got := d.Get("max_budget"); got != 750.0 {
		t.Fatalf("max_budget = %v, want 750", got)
	}
	wantTags := []interface{}{"team:customer-insights", "environment:production"}
	if got := d.Get("tags"); !reflect.DeepEqual(got, wantTags) {
		t.Fatalf("tags = %v, want %v", got, wantTags)
	}
	wantEmails := []interface{}{"finops@example.com"}
	if got := d.Get("soft_budget_alerting_emails"); !reflect.DeepEqual(got, wantEmails) {
		t.Fatalf("soft_budget_alerting_emails = %v, want %v", got, wantEmails)
	}
	wantMetadata := map[string]interface{}{"department": "customer-insights"}
	if got := d.Get("metadata"); !reflect.DeepEqual(got, wantMetadata) {
		t.Fatalf("metadata = %v, want %v (server-managed team_member_budget_id dropped)", got, wantMetadata)
	}
}

func TestTeamUpdateClearsRemovedTagsAndSoftBudget(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"insights"},"keys":[],"team_memberships":[]}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_alias":                  "insights",
		"soft_budget":                 600.0,
		"tags":                        []interface{}{"team:to-be-removed"},
		"soft_budget_alerting_emails": []interface{}{"ops@example.com"},
		"metadata":                    map[string]interface{}{"department": "eng"},
	})
	priorData.SetId("team-1")
	prior := priorData.State()
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias":   "insights",
		"metadata":     map[string]interface{}{"department": "eng"},
		"clear_fields": []interface{}{"soft_budget"},
	})
	diff, err := res.Diff(context.Background(), prior, config, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}

	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}

	if got, ok := captured["soft_budget"]; !ok || got != nil {
		t.Fatalf("payload soft_budget = %v (present=%v), want explicit null", got, ok)
	}
	if got := captured["tags"]; !reflect.DeepEqual(got, []interface{}{}) {
		t.Fatalf("payload tags = %v, want []", got)
	}
	if got := captured["metadata"]; !reflect.DeepEqual(got, map[string]interface{}{"department": "eng"}) {
		t.Fatalf("payload metadata = %v, want department only", got)
	}
}

func TestTeamReadClearsSoftBudgetWhenProxyReturnsNull(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"insights","soft_budget":null},"keys":[],"team_memberships":[]}`)
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, ResourceLiteLLMTeam().Schema, map[string]interface{}{
		"team_alias":  "insights",
		"soft_budget": 600.0,
	})
	d.SetId("team-1")

	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}

	if got := d.Get("soft_budget"); got != 0.0 {
		t.Fatalf("soft_budget = %v, want cleared after the proxy returned null", got)
	}
}

func newTeamResourceData(t *testing.T, raw map[string]interface{}) *schema.ResourceData {
	t.Helper()
	return schema.TestResourceDataRaw(t, ResourceLiteLLMTeam().Schema, raw)
}

func TestBuildTeamDataIncludesNewFields(t *testing.T) {
	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias":                  "eng",
		"model_aliases":               map[string]interface{}{"gpt": "gpt-5.2"},
		"guardrails":                  []interface{}{"pii-mask"},
		"prompts":                     []interface{}{"prompt-1"},
		"team_member_budget":          5.0,
		"team_member_budget_duration": "30d",
		"team_member_rpm_limit":       10,
		"team_member_tpm_limit":       1000,
		"team_member_key_duration":    "7d",
		"allowed_passthrough_routes":  []interface{}{"/vertex-ai"},
	})

	data := buildTeamData(d, "team-1")

	for _, k := range []string{
		"model_aliases", "guardrails", "prompts", "team_member_budget",
		"team_member_budget_duration", "team_member_rpm_limit", "team_member_tpm_limit",
		"team_member_key_duration", "allowed_passthrough_routes",
	} {
		if _, ok := data[k]; !ok {
			t.Errorf("buildTeamData missing %s", k)
		}
	}
	if data["team_id"] != "team-1" || data["team_alias"] != "eng" {
		t.Errorf("identity fields wrong: %v", data)
	}
}

func TestTeamReadMapsNewFields(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"guardrails": ["pii-mask"],
			"team_member_budget": 5.0,
			"team_member_rpm_limit": 10
		}
	}`)
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	d := newTeamResourceData(t, map[string]interface{}{"team_alias": "config-alias"})
	d.SetId("team-1")

	if err := resourceLiteLLMTeamRead(d, client); err != nil {
		t.Fatalf("read returned error: %v", err)
	}
	if got := d.Get("guardrails").([]interface{}); len(got) != 1 || got[0] != "pii-mask" {
		t.Errorf("guardrails = %v, want [pii-mask]", got)
	}
	if got := d.Get("team_member_budget").(float64); got != 5.0 {
		t.Errorf("team_member_budget = %v, want 5.0", got)
	}
	if got := d.Get("team_member_rpm_limit").(int); got != 10 {
		t.Errorf("team_member_rpm_limit = %v, want 10", got)
	}
}

func TestTeamReadMapsPerModelLimitsFromMetadata(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"model_rpm_limit": null,
			"model_tpm_limit": null,
			"metadata": {
				"department": "eng",
				"model_rpm_limit": {"gpt-4o-mini": 250},
				"model_tpm_limit": {"gpt-4o-mini": 5000}
			}
		}
	}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias":      "eng",
		"model_rpm_limit": map[string]interface{}{"gpt-4o-mini": 100},
		"metadata":        map[string]interface{}{"department": "eng"},
	})
	d.SetId("team-1")

	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read returned error: %v", err)
	}
	if got := d.Get("model_rpm_limit"); !reflect.DeepEqual(got, map[string]interface{}{"gpt-4o-mini": 250}) {
		t.Errorf("model_rpm_limit = %v, want server value 250", got)
	}
	if got := d.Get("model_tpm_limit"); !reflect.DeepEqual(got, map[string]interface{}{"gpt-4o-mini": 5000}) {
		t.Errorf("model_tpm_limit = %v, want server value 5000", got)
	}
	if got := d.Get("metadata"); !reflect.DeepEqual(got, map[string]interface{}{"department": "eng"}) {
		t.Errorf("metadata = %v, want per-model limits kept out of the string map", got)
	}
}

func TestTeamUpdateClearsRemovedPerModelLimits(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_alias":      "eng",
		"model_rpm_limit": map[string]interface{}{"gpt-4o-mini": 100},
		"model_tpm_limit": map[string]interface{}{"gpt-4o-mini": 5000},
	})
	priorData.SetId("team-1")
	prior := priorData.State()
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias":   "eng",
		"clear_fields": []interface{}{"model_rpm_limit", "model_tpm_limit"},
	})
	diff, err := res.Diff(context.Background(), prior, config, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}

	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	for _, k := range []string{"model_rpm_limit", "model_tpm_limit"} {
		if got, ok := captured[k]; !ok || !reflect.DeepEqual(got, map[string]interface{}{}) {
			t.Errorf("payload %s = %v (present=%v), want explicit empty map", k, got, ok)
		}
	}
}

// rpm_limit_type / tpm_limit_type are accepted by /team/new but not
// /team/update, so create must send them and update must not.
func TestTeamLimitTypesSentOnCreateOnly(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id": "x", "team_info": {"team_alias": "eng"}}`)
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias":     "eng",
		"rpm_limit_type": "guaranteed_throughput",
		"tpm_limit_type": "best_effort_throughput",
	})

	if err := resourceLiteLLMTeamCreate(d, client); err != nil {
		t.Fatalf("create returned error: %v", err)
	}
	if captured["rpm_limit_type"] != "guaranteed_throughput" || captured["tpm_limit_type"] != "best_effort_throughput" {
		t.Errorf("create payload missing limit types: %v", captured)
	}

	captured = nil
	if err := resourceLiteLLMTeamUpdate(d, client); err != nil {
		t.Fatalf("update returned error: %v", err)
	}
	for _, k := range []string{"rpm_limit_type", "tpm_limit_type"} {
		if _, present := captured[k]; present {
			t.Errorf("update payload unexpectedly contains %s", k)
		}
	}
}

func TestHandleResponseAcceptsFullSuccessRange(t *testing.T) {
	tests := []struct {
		name       string
		statusCode int
		wantErr    bool
	}{
		{name: "200 OK", statusCode: http.StatusOK, wantErr: false},
		{name: "201 Created", statusCode: http.StatusCreated, wantErr: false},
		{name: "202 Accepted", statusCode: http.StatusAccepted, wantErr: false},
		{name: "204 No Content", statusCode: http.StatusNoContent, wantErr: false},
		{name: "400 Bad Request", statusCode: http.StatusBadRequest, wantErr: true},
		{name: "404 Not Found", statusCode: http.StatusNotFound, wantErr: true},
		{name: "409 Conflict", statusCode: http.StatusConflict, wantErr: true},
		{name: "500 Internal Server Error", statusCode: http.StatusInternalServerError, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			rec.WriteHeader(tt.statusCode)
			rec.WriteString(`{"access_group_id":"ag-1","access_group_name":"uag-baseline"}`)
			resp := rec.Result()

			err := handleResponse(resp, "creating unified access group")

			if tt.wantErr {
				if err == nil {
					t.Fatalf("handleResponse returned no error for status %d", tt.statusCode)
				}
				return
			}
			if err != nil {
				t.Fatalf("handleResponse returned unexpected error for status %d: %v", tt.statusCode, err)
			}
		})
	}
}

func TestTeamCreateSendsTeamMemberModelMaxBudget(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias":                   "eng",
		"team_member_model_max_budget": `{"claude-opus": {"budget_limit": 400, "time_period": "1d"}}`,
	})
	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	want := map[string]interface{}{"claude-opus": map[string]interface{}{"budget_limit": 400.0, "time_period": "1d"}}
	if got := captured["team_member_model_max_budget"]; !reflect.DeepEqual(got, want) {
		t.Fatalf("payload team_member_model_max_budget = %v, want %v", got, want)
	}
}

func TestTeamReadMapsTeamMemberModelMaxBudgetFromBudgetTable(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"team_member_budget_table": {
				"max_budget": 500.0,
				"model_max_budget": {"claude-opus": {"max_budget": 400.0, "budget_duration": "1d"}}
			}
		}
	}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{"team_alias": "eng"})
	d.SetId("team-1")
	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read returned error: %v", err)
	}

	var got map[string]interface{}
	if err := json.Unmarshal([]byte(d.Get("team_member_model_max_budget").(string)), &got); err != nil {
		t.Fatalf("team_member_model_max_budget in state is not JSON: %v", err)
	}
	want := map[string]interface{}{"claude-opus": map[string]interface{}{"max_budget": 400.0, "budget_duration": "1d"}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("team_member_model_max_budget = %v, want %v", got, want)
	}
}

func TestTeamReadClearsTeamMemberModelMaxBudgetWhenAbsent(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng","team_member_budget_table":{"model_max_budget":null}}}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias":                   "eng",
		"team_member_model_max_budget": `{"claude-opus": {"budget_limit": 400, "time_period": "1d"}}`,
	})
	d.SetId("team-1")
	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read returned error: %v", err)
	}
	if got := d.Get("team_member_model_max_budget").(string); got != "" {
		t.Errorf("team_member_model_max_budget = %q, want empty so drift shows up", got)
	}
}

func TestTeamUpdateClearsRemovedTeamMemberModelMaxBudget(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_alias":                   "eng",
		"team_member_model_max_budget": `{"claude-opus": {"budget_limit": 400, "time_period": "1d"}}`,
	})
	priorData.SetId("team-1")
	prior := priorData.State()
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias":   "eng",
		"clear_fields": []interface{}{"team_member_model_max_budget"},
	})
	diff, err := res.Diff(context.Background(), prior, config, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}

	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if got, ok := captured["team_member_model_max_budget"]; !ok || !reflect.DeepEqual(got, map[string]interface{}{}) {
		t.Errorf("payload team_member_model_max_budget = %v (present=%v), want explicit empty object", got, ok)
	}
}

func TestTeamMemberModelMaxBudgetAliasesAreEquivalent(t *testing.T) {
	configured := `{"claude-opus": {"budget_limit": 400, "time_period": "1d"}}`
	stored := `{"claude-opus":{"max_budget":400,"budget_duration":"1d"}}`
	if !teamMemberModelMaxBudgetEquivalent("", stored, configured, nil) {
		t.Fatalf("budget_limit/time_period should match the stored max_budget/budget_duration spelling")
	}
	if teamMemberModelMaxBudgetEquivalent("", stored, `{"claude-opus": {"budget_limit": 300, "time_period": "1d"}}`, nil) {
		t.Fatalf("a changed limit must not be suppressed")
	}
}

func TestTeamMemberModelMaxBudgetRejectsUnknownFields(t *testing.T) {
	schema := ResourceLiteLLMTeam().Schema["team_member_model_max_budget"]
	for _, bad := range []string{
		`{"claude-opus": {"limit": 400}}`,
		`{"claude-opus": {"budget_limit": 400, "time_period": "1d", "tpm_limit": 1000}}`,
		`{"claude-opus": {"budget_limit": 400, "time_period": "1d", "rpm_limit": 10}}`,
	} {
		if _, errs := schema.ValidateFunc(bad, "team_member_model_max_budget"); len(errs) == 0 {
			t.Errorf("expected %s to be rejected", bad)
		}
	}
	if _, errs := schema.ValidateFunc(`{"claude-opus": {"budget_limit": 400, "time_period": "1d"}}`, "team_member_model_max_budget"); len(errs) != 0 {
		t.Fatalf("valid config rejected: %v", errs)
	}
}

func TestTeamCreateOmitsTeamMemberModelMaxBudgetWhenUnset(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{"team_alias": "eng"})
	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if got, ok := captured["team_member_model_max_budget"]; ok {
		t.Fatalf("payload team_member_model_max_budget = %v, want key absent", got)
	}
}

func TestTeamCreateOmitsEmptyTeamMemberModelMaxBudget(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias":                   "eng",
		"team_member_model_max_budget": `{}`,
	})
	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if got, ok := captured["team_member_model_max_budget"]; ok {
		t.Fatalf("payload team_member_model_max_budget = %v, want key absent so no empty member budget row is created", got)
	}
}

func teamUpdateData(t *testing.T, prior, config map[string]interface{}) *schema.ResourceData {
	t.Helper()
	res := ResourceLiteLLMTeam()
	priorData := schema.TestResourceDataRaw(t, res.Schema, prior)
	priorData.SetId("team-1")
	state := priorData.State()
	diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(state, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}
	return d
}

func TestTeamUpdateSendsChangedTeamMemberModelMaxBudget(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	d := teamUpdateData(t,
		map[string]interface{}{"team_alias": "eng", "team_member_model_max_budget": `{"claude-opus": {"budget_limit": 400, "time_period": "1d"}}`},
		map[string]interface{}{"team_alias": "eng", "team_member_model_max_budget": `{"claude-opus": {"budget_limit": 300, "time_period": "1d"}}`},
	)
	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	want := map[string]interface{}{"claude-opus": map[string]interface{}{"budget_limit": 300.0, "time_period": "1d"}}
	if got := captured["team_member_model_max_budget"]; !reflect.DeepEqual(got, want) {
		t.Fatalf("payload team_member_model_max_budget = %v, want %v", got, want)
	}
}

func TestTeamUpdateSendsMemberBudgetWithPerModelBudget(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	d := teamUpdateData(t,
		map[string]interface{}{"team_alias": "eng"},
		map[string]interface{}{
			"team_alias":                   "eng",
			"team_member_budget":           500.0,
			"team_member_budget_duration":  "1d",
			"team_member_model_max_budget": `{"claude-opus": {"budget_limit": 400, "time_period": "1d"}}`,
		},
	)
	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if got := captured["team_member_budget"]; got != 500.0 {
		t.Errorf("payload team_member_budget = %v, want 500", got)
	}
	if got := captured["team_member_budget_duration"]; got != "1d" {
		t.Errorf("payload team_member_budget_duration = %v, want 1d", got)
	}
	want := map[string]interface{}{"claude-opus": map[string]interface{}{"budget_limit": 400.0, "time_period": "1d"}}
	if got := captured["team_member_model_max_budget"]; !reflect.DeepEqual(got, want) {
		t.Errorf("payload team_member_model_max_budget = %v, want %v", got, want)
	}
}

func TestTeamReadWithoutMemberBudgetTableLeavesFieldEmpty(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"eng"}}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{"team_alias": "eng"})
	d.SetId("team-1")
	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read returned error: %v", err)
	}
	if got := d.Get("team_member_model_max_budget").(string); got != "" {
		t.Errorf("team_member_model_max_budget = %q, want empty", got)
	}
}

func TestTeamUpdateAbortsWhenTeamInfoFails(t *testing.T) {
	for _, status := range []int{http.StatusInternalServerError, http.StatusServiceUnavailable, http.StatusAccepted} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			updateCalled := false
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				switch r.URL.Path {
				case endpointTeamInfo:
					w.WriteHeader(status)
					w.Write([]byte(`{"error":"team info unavailable"}`))
				case endpointTeamUpdate:
					updateCalled = true
					w.Write([]byte(`{}`))
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer srv.Close()

			d := newTeamResourceData(t, map[string]interface{}{
				"team_alias": "insights",
				"max_budget": 200.0,
				"metadata":   map[string]interface{}{"department": "eng"},
			})
			d.SetId("team-1")
			if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err == nil {
				t.Error("update succeeded despite team info failure")
			}
			if updateCalled {
				t.Error("team update was called after team info failure")
			}
		})
	}
}

func TestTeamUpdateKeepsServerMetadataTerraformDoesNotOwn(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"insights","metadata":{
		"department":"eng",
		"retired":"yes",
		"logging":[{"callback_name":"langfuse","callback_type":"success","callback_vars":{"langfuse_secret_key":"litellm_enc::abc"}}],
		"callback_settings":{"callbacks":["langsmith"]},
		"soft_budget_alerting_emails":["ops@example.com"],
		"guardrails":["pii-mask"],
		"team_member_budget_id":"budget-1"
	}},"keys":[],"team_memberships":[]}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_alias":                  "insights",
		"max_budget":                  100.0,
		"guardrails":                  []interface{}{"pii-mask"},
		"soft_budget_alerting_emails": []interface{}{"ops@example.com"},
		"metadata":                    map[string]interface{}{"department": "eng", "retired": "yes"},
	})
	priorData.SetId("team-1")
	prior := priorData.State()
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"max_budget": 200.0,
		"metadata":   map[string]interface{}{"department": "eng"},
	})
	diff, err := res.Diff(context.Background(), prior, config, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}

	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}

	want := map[string]interface{}{
		"department":            "eng",
		"logging":               []interface{}{map[string]interface{}{"callback_name": "langfuse", "callback_type": "success", "callback_vars": map[string]interface{}{"langfuse_secret_key": "litellm_enc::abc"}}},
		"callback_settings":     map[string]interface{}{"callbacks": []interface{}{"langsmith"}},
		"team_member_budget_id": "budget-1",
	}
	if got := captured["metadata"]; !reflect.DeepEqual(got, want) {
		t.Fatalf("payload metadata = %v, want %v", got, want)
	}
}

func TestTeamReadMatchesManagedCallbacksByIdentity(t *testing.T) {
	checkManagedCallbackRefresh(t, func(t *testing.T, prior, stored []interface{}) []interface{} {
		payload, err := json.Marshal(map[string]interface{}{"team_info": map[string]interface{}{
			"team_id": "team-1", "metadata": map[string]interface{}{"logging": stored},
		}})
		if err != nil {
			t.Fatal(err)
		}
		var captured map[string]interface{}
		srv := newTeamTestServer(t, &captured, string(payload))
		defer srv.Close()
		d := newTeamResourceData(t, map[string]interface{}{loggingCallbackAttr: prior})
		d.SetId("team-1")
		if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
			t.Fatalf("read failed: %v", err)
		}
		return d.Get(loggingCallbackAttr).([]interface{})
	})
}

func TestTeamCreateSendsNativeLoggingCallback(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_info":{"team_alias":"insights","metadata":{
		"logging":[{"callback_name":"langfuse","callback_type":"success_and_failure","callback_vars":{"langfuse_secret_key":"litellm_enc::example"}}]
	}}}`)
	defer srv.Close()
	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias": "insights",
		"metadata":   map[string]interface{}{"department": "engineering"},
		"logging_callback": []interface{}{map[string]interface{}{
			"callback_name":    "langfuse",
			"callback_vars_wo": `{"langfuse_secret_key":"create-fixture"}`, "callback_vars_wo_version": 1,
		}},
	})
	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	want := map[string]interface{}{
		"department": "engineering",
		"logging": []interface{}{map[string]interface{}{
			"callback_name": "langfuse", "callback_type": "success_and_failure",
			"callback_vars": map[string]interface{}{"langfuse_secret_key": "create-fixture"},
		}},
	}
	if got := captured["metadata"]; !reflect.DeepEqual(got, want) {
		t.Errorf("create metadata = %v, want %v", got, want)
	}
}

func TestTeamCallbackRotationKeepsCurrentServerMetadata(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_info":{"team_id":"team-1","team_alias":"insights","metadata":{
		"department":"server-department",
		"tags":["server-tag"],
		"guardrails":["server-guardrail"],
		"soft_budget_alerting_emails":["ops@example.com"],
		"logging":[{"callback_name":"langfuse","callback_type":"success","callback_vars":{"langfuse_secret_key":"litellm_enc::old"}}]
	}}}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	prior := &terraform.InstanceState{ID: "team-1", Attributes: map[string]string{
		"team_alias": "insights", "metadata.%": "1", "metadata.department": "planned-department",
		"logging_callback.#": "1", "logging_callback.0.callback_name": "langfuse",
		"logging_callback.0.callback_type": "success", "logging_callback.0.callback_vars_wo_version": "1",
	}}
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"metadata":   map[string]interface{}{"department": "planned-department"},
		"logging_callback": []interface{}{map[string]interface{}{
			"callback_name": "langfuse", "callback_type": "success",
			"callback_vars_wo": `{"langfuse_secret_key":"rotated-fixture"}`, "callback_vars_wo_version": 2,
		}},
	})
	client := NewClient(srv.URL, "test-key", true)
	diff, err := res.Diff(context.Background(), prior, config, client)
	if err != nil || diff == nil {
		t.Fatalf("expected a callback diff, got %v, error %v", diff, err)
	}
	if _, diags := res.Apply(context.Background(), prior, diff, client); diags.HasError() {
		t.Fatalf("apply failed: %v", diags)
	}
	want := map[string]interface{}{
		"department":                  "server-department",
		"tags":                        []interface{}{"server-tag"},
		"guardrails":                  []interface{}{"server-guardrail"},
		"soft_budget_alerting_emails": []interface{}{"ops@example.com"},
		"logging": []interface{}{map[string]interface{}{
			"callback_name": "langfuse", "callback_type": "success",
			"callback_vars": map[string]interface{}{"langfuse_secret_key": "rotated-fixture"},
		}},
	}
	if got := captured["metadata"]; !reflect.DeepEqual(got, want) {
		t.Errorf("sent metadata = %v, want %v", got, want)
	}
}

func TestTeamCallbackRotationClearsRemovedGuardrails(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_info":{"team_id":"team-1","team_alias":"insights","metadata":{
		"department":"server-department","guardrails":["old-guardrail"],"tags":["server-tag"],
		"logging":[{"callback_name":"langfuse","callback_type":"success"}]
	}}}`)
	defer srv.Close()
	res := ResourceLiteLLMTeam()
	prior := &terraform.InstanceState{ID: "team-1", Attributes: map[string]string{
		"team_alias": "insights", "guardrails.#": "1", "guardrails.0": "old-guardrail",
		"logging_callback.#": "1", "logging_callback.0.callback_name": "langfuse",
		"logging_callback.0.callback_type": "success", "logging_callback.0.callback_vars_wo_version": "1",
	}}
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"logging_callback": []interface{}{map[string]interface{}{
			"callback_name": "langfuse", "callback_type": "success",
			"callback_vars_wo": `{"langfuse_secret_key":"rotated-fixture"}`, "callback_vars_wo_version": 2,
		}},
	})
	client := NewClient(srv.URL, "test-key", true)
	diff, err := res.Diff(context.Background(), prior, config, client)
	if err != nil || diff == nil {
		t.Fatalf("expected a callback and guardrail diff, got %v, error %v", diff, err)
	}
	if _, diags := res.Apply(context.Background(), prior, diff, client); diags.HasError() {
		t.Fatalf("apply failed: %v", diags)
	}
	want := map[string]interface{}{
		"department": "server-department",
		"tags":       []interface{}{"server-tag"},
		"logging": []interface{}{map[string]interface{}{
			"callback_name": "langfuse", "callback_type": "success",
			"callback_vars": map[string]interface{}{"langfuse_secret_key": "rotated-fixture"},
		}},
	}
	if got := captured["metadata"]; !reflect.DeepEqual(got, want) {
		t.Errorf("sent metadata = %v, want %v", got, want)
	}
}

func TestTeamLoggingCallbackConflictsWithLegacyMetadata(t *testing.T) {
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"metadata":   map[string]interface{}{"logging": "[]"},
		"logging_callback": []interface{}{map[string]interface{}{
			"callback_name": "langfuse", "callback_vars_wo": "{}", "callback_vars_wo_version": 1,
		}},
	})
	if _, err := ResourceLiteLLMTeam().Diff(context.Background(), nil, config, nil); err == nil {
		t.Error("plan accepted both logging_callback and metadata.logging")
	}
}
func TestTeamReadExposesUndeclaredMetadataInServerMetadata(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"insights","metadata":{
		"department":"eng",
		"server_side":"x",
		"nested":{"k":"v"},
		"tags":["team:eng"],
		"soft_budget_alerting_emails":["ops@example.com"],
		"guardrails":["pii-mask"],
		"prompts":["p1"],
		"model_rpm_limit":{"gpt-4o":10},
		"model_tpm_limit":{"gpt-4o":1000},
		"allowed_passthrough_routes":["/v1/custom"],
		"team_member_key_duration":"1d",
		"rpm_limit_type":"guaranteed_throughput",
		"tpm_limit_type":"best_effort_throughput",
		"team_member_budget_id":"budget-1",
		"secret_manager_settings":{"namespace":"prod"}
	}}}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias": "insights",
		"metadata":   map[string]interface{}{"department": "eng"},
	})
	d.SetId("team-1")
	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}

	want := map[string]interface{}{
		"department":  "eng",
		"server_side": "x",
		"nested":      `{"k":"v"}`,
	}
	if got := d.Get("server_metadata"); !reflect.DeepEqual(got, want) {
		t.Errorf("server_metadata = %v, want %v", got, want)
	}
	wantDeclared := map[string]interface{}{"department": "eng"}
	if got := d.Get("metadata"); !reflect.DeepEqual(got, wantDeclared) {
		t.Errorf("metadata = %v, want only declared keys %v", got, wantDeclared)
	}
}

func TestTeamRefreshAndUpdatePreservesUndeclaredStringMetadata(t *testing.T) {
	storedMetadata := map[string]interface{}{
		"department": "eng",
		"ui_string":  "added-outside-terraform",
	}
	var patchPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPatch && r.URL.Path == "/team/team-1":
			_ = json.NewDecoder(r.Body).Decode(&patchPayload)
			if metaPatch, ok := patchPayload["metadata"].(map[string]interface{}); ok {
				for k, v := range metaPatch {
					if v == nil {
						delete(storedMetadata, k)
					} else {
						storedMetadata[k] = v
					}
				}
			}
			w.Write([]byte(`{"team_id":"team-1"}`))
		case r.URL.Path == endpointTeamInfo:
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"team_id": "team-1",
				"team_info": map[string]interface{}{
					"team_id":    "team-1",
					"team_alias": "insights",
					"metadata":   storedMetadata,
				},
			})
		case r.URL.Path == endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	res := ResourceLiteLLMTeam()
	prior := &terraform.InstanceState{ID: "team-1", Attributes: map[string]string{
		"team_alias":          "insights",
		"metadata.%":          "1",
		"metadata.department": "eng",
	}}
	refreshed, diags := res.RefreshWithoutUpgrade(context.Background(), prior, client)
	if diags.HasError() {
		t.Fatalf("refresh failed: %v", diags)
	}
	if refreshed.Attributes["metadata.ui_string"] != "" {
		t.Fatalf("refresh copied undeclared string into metadata: %v", refreshed.Attributes)
	}
	if refreshed.Attributes["server_metadata.ui_string"] != "added-outside-terraform" {
		t.Fatalf("server_metadata.ui_string = %q, want added-outside-terraform", refreshed.Attributes["server_metadata.ui_string"])
	}

	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"metadata":   map[string]interface{}{"department": "platform"},
	})
	diff, err := res.Diff(context.Background(), refreshed, config, client)
	if err != nil || diff == nil {
		t.Fatalf("expected diff, got %v, err %v", diff, err)
	}
	if _, diags := res.Apply(context.Background(), refreshed, diff, client); diags.HasError() {
		t.Fatalf("apply failed: %v", diags)
	}

	if got := patchPayload["metadata"]; !reflect.DeepEqual(got, map[string]interface{}{"department": "platform"}) {
		t.Errorf("PATCH metadata = %#v, want only declared department", got)
	}
	if storedMetadata["ui_string"] != "added-outside-terraform" {
		t.Errorf("undeclared string metadata was deleted: %#v", storedMetadata)
	}
}

func TestTeamReadOmitsServerCallbackVars(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"insights","metadata":{
		"logging":[{"callback_name":"langfuse","callback_vars":{"langfuse_secret_key":"litellm_enc::example"}}],
		"callback_settings":"{\"callback_vars\":{\"langfuse_secret_key\":\"legacy-value\"}}"
	}}}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{"team_alias": "insights"})
	d.SetId("team-1")
	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}

	want := map[string]interface{}{"logging": `[{"callback_name":"langfuse"}]`}
	if got := d.Get("server_metadata"); !reflect.DeepEqual(got, want) {
		t.Errorf("server_metadata = %v, want %v", got, want)
	}
}

func TestTeamUpdatePatchesOnlyDeclaredMetadataWithoutPrefetch(t *testing.T) {
	storedMetadata := map[string]interface{}{
		"department":                  "eng",
		"retired":                     "yes",
		"soft_budget_alerting_emails": []interface{}{"ops@example.com"},
		"ui_nested":                   map[string]interface{}{"owner": "ops"},
		"ui_concurrent":               map[string]interface{}{"flag": true},
		"logging":                     []interface{}{map[string]interface{}{"callback_name": "langfuse", "callback_vars": map[string]interface{}{"secret": "enc"}}},
	}

	var patchPayload map[string]interface{}
	patchCalled := false
	legacyUpdateCalled := false
	infoCallsBeforePatch := 0

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPatch && r.URL.Path == "/team/team-1":
			patchCalled = true
			if err := json.NewDecoder(r.Body).Decode(&patchPayload); err != nil {
				t.Errorf("decode patch body: %v", err)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			if metaPatch, ok := patchPayload["metadata"].(map[string]interface{}); ok {
				for k, v := range metaPatch {
					if v == nil {
						delete(storedMetadata, k)
					} else {
						storedMetadata[k] = v
					}
				}
			}
			w.Write([]byte(`{"team_id":"team-1"}`))
		case r.URL.Path == endpointTeamUpdate:
			legacyUpdateCalled = true
			w.Write([]byte(`{}`))
		case r.URL.Path == endpointTeamInfo:
			if !patchCalled {
				infoCallsBeforePatch++
			}
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"team_id": "team-1",
				"team_info": map[string]interface{}{
					"team_id":    "team-1",
					"team_alias": "insights",
					"max_budget": 200.0,
					"metadata":   storedMetadata,
				},
			})
		case r.URL.Path == endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := teamUpdateData(t,
		map[string]interface{}{
			"team_alias":                  "insights",
			"max_budget":                  100.0,
			"soft_budget_alerting_emails": []interface{}{"ops@example.com"},
			"metadata":                    map[string]interface{}{"department": "eng", "retired": "yes"},
		},
		map[string]interface{}{
			"team_alias": "insights",
			"max_budget": 200.0,
			"metadata":   map[string]interface{}{"department": "platform", "added": "true"},
		},
	)
	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}

	if !patchCalled {
		t.Fatal("expected PATCH /team/team-1 to be called")
	}
	if legacyUpdateCalled {
		t.Error("expected POST /team/update not to be called when PATCH succeeds")
	}
	if infoCallsBeforePatch != 0 {
		t.Errorf("GET /team/info called %d times before PATCH, want 0", infoCallsBeforePatch)
	}
	if _, present := patchPayload["server_metadata"]; present {
		t.Errorf("computed server_metadata was sent on PATCH: %v", patchPayload["server_metadata"])
	}

	wantPatchMetadata := map[string]interface{}{
		"department":                  "platform",
		"added":                       "true",
		"retired":                     nil,
		"soft_budget_alerting_emails": nil,
	}
	if got := patchPayload["metadata"]; !reflect.DeepEqual(got, wantPatchMetadata) {
		t.Fatalf("PATCH metadata = %#v, want %#v", got, wantPatchMetadata)
	}

	wantServerMetadata := map[string]interface{}{
		"department":    "platform",
		"added":         "true",
		"ui_nested":     `{"owner":"ops"}`,
		"ui_concurrent": `{"flag":true}`,
		"logging":       `[{"callback_name":"langfuse"}]`,
	}
	if got := d.Get("server_metadata"); !reflect.DeepEqual(got, wantServerMetadata) {
		t.Errorf("refreshed server_metadata = %v, want %v", got, wantServerMetadata)
	}
}

func TestTeamUpdatePatchCallbackRotationOnlyPatchesLogging(t *testing.T) {
	var patchPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPatch && r.URL.Path == "/team/team-1":
			_ = json.NewDecoder(r.Body).Decode(&patchPayload)
			w.Write([]byte(`{"team_id":"team-1"}`))
		case r.URL.Path == endpointTeamInfo:
			w.Write([]byte(`{"team_info":{"team_id":"team-1","team_alias":"insights","metadata":{
				"department":"server-department",
				"guardrails":["old-guardrail"],
				"logging":[
					{"callback_name":"langfuse","callback_type":"success","callback_vars":{"langfuse_secret_key":"litellm_enc::old"}},
					{"callback_name":"datadog","callback_type":"failure","callback_vars":{"dd_api_key":"litellm_enc::dd"}}
				]
			}}}`))
		case r.URL.Path == endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	prior := &terraform.InstanceState{ID: "team-1", Attributes: map[string]string{
		"team_alias": "insights", "metadata.%": "1", "metadata.department": "planned-department",
		"guardrails.#": "1", "guardrails.0": "old-guardrail",
		"logging_callback.#": "1", "logging_callback.0.callback_name": "langfuse",
		"logging_callback.0.callback_type": "success", "logging_callback.0.callback_vars_wo_version": "1",
	}}
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"metadata":   map[string]interface{}{"department": "planned-department"},
		"logging_callback": []interface{}{map[string]interface{}{
			"callback_name": "langfuse", "callback_type": "success",
			"callback_vars_wo": `{"langfuse_secret_key":"rotated-fixture"}`, "callback_vars_wo_version": 2,
		}},
	})
	client := NewClient(srv.URL, "test-key", true)
	diff, err := res.Diff(context.Background(), prior, config, client)
	if err != nil || diff == nil {
		t.Fatalf("expected diff, got %v, err %v", diff, err)
	}
	if _, diags := res.Apply(context.Background(), prior, diff, client); diags.HasError() {
		t.Fatalf("apply failed: %v", diags)
	}

	want := map[string]interface{}{
		"guardrails": nil,
		"logging": []interface{}{
			map[string]interface{}{
				"callback_name": "langfuse", "callback_type": "success",
				"callback_vars": map[string]interface{}{"langfuse_secret_key": "rotated-fixture"},
			},
			map[string]interface{}{
				"callback_name": "datadog", "callback_type": "failure",
				"callback_vars": map[string]interface{}{"dd_api_key": "litellm_enc::dd"},
			},
		},
	}
	if got := patchPayload["metadata"]; !reflect.DeepEqual(got, want) {
		t.Errorf("PATCH metadata = %#v, want %#v", got, want)
	}
}

func TestTeamUpdatePatchRemovesLastLoggingCallbackWithNull(t *testing.T) {
	var patchPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPatch && r.URL.Path == "/team/team-1":
			_ = json.NewDecoder(r.Body).Decode(&patchPayload)
			w.Write([]byte(`{"team_id":"team-1"}`))
		case r.URL.Path == endpointTeamInfo:
			w.Write([]byte(`{"team_info":{"team_id":"team-1","team_alias":"insights","metadata":{
				"logging":[{"callback_name":"langfuse","callback_type":"success","callback_vars":{"langfuse_secret_key":"litellm_enc::old"}}]
			}}}`))
		case r.URL.Path == endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	prior := &terraform.InstanceState{ID: "team-1", Attributes: map[string]string{
		"team_alias":         "insights",
		"logging_callback.#": "1", "logging_callback.0.callback_name": "langfuse",
		"logging_callback.0.callback_type": "success", "logging_callback.0.callback_vars_wo_version": "1",
	}}
	config := terraform.NewResourceConfigRaw(map[string]interface{}{"team_alias": "insights"})
	client := NewClient(srv.URL, "test-key", true)
	diff, err := res.Diff(context.Background(), prior, config, client)
	if err != nil || diff == nil {
		t.Fatalf("expected diff, got %v, err %v", diff, err)
	}
	if _, diags := res.Apply(context.Background(), prior, diff, client); diags.HasError() {
		t.Fatalf("apply failed: %v", diags)
	}

	want := map[string]interface{}{"logging": nil}
	if got := patchPayload["metadata"]; !reflect.DeepEqual(got, want) {
		t.Errorf("PATCH metadata = %#v, want %#v", got, want)
	}
}

func TestTeamUpdateFallsBackToLegacyPostOn404And405(t *testing.T) {
	for _, status := range []int{http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusUnauthorized, http.StatusForbidden} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			var legacyPayload map[string]interface{}
			patchCalled := false
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				switch {
				case r.Method == http.MethodPatch && r.URL.Path == "/team/team-1":
					patchCalled = true
					w.WriteHeader(status)
					w.Write([]byte(`{"detail":"Not Found"}`))
				case r.Method == http.MethodPost && r.URL.Path == endpointTeamUpdate:
					_ = json.NewDecoder(r.Body).Decode(&legacyPayload)
					w.Write([]byte(`{}`))
				case r.URL.Path == endpointTeamInfo:
					w.Write([]byte(`{"team_info":{"team_id":"team-1","team_alias":"insights","metadata":{"department":"eng","ui_only":{"k":"v"}}}}`))
				case r.URL.Path == endpointTeamPermissionsList:
					w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer srv.Close()

			d := teamUpdateData(t,
				map[string]interface{}{"team_alias": "insights", "metadata": map[string]interface{}{"department": "eng"}},
				map[string]interface{}{"team_alias": "insights", "metadata": map[string]interface{}{"department": "platform"}},
			)
			if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("update failed: %v", err)
			}
			if !patchCalled {
				t.Fatal("expected PATCH to be attempted before fallback")
			}
			want := map[string]interface{}{
				"department": "platform",
				"ui_only":    map[string]interface{}{"k": "v"},
			}
			if got := legacyPayload["metadata"]; !reflect.DeepEqual(got, want) {
				t.Errorf("fallback POST metadata = %#v, want %#v", got, want)
			}
		})
	}
}

func TestTeamUpdateDoesNotFallBackOn500(t *testing.T) {
	legacyCalled := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPatch && r.URL.Path == "/team/team-1":
			w.WriteHeader(http.StatusInternalServerError)
			w.Write([]byte(`{"error":"boom"}`))
		case r.URL.Path == endpointTeamUpdate:
			legacyCalled = true
			w.Write([]byte(`{}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := teamUpdateData(t,
		map[string]interface{}{"team_alias": "insights", "metadata": map[string]interface{}{"department": "eng"}},
		map[string]interface{}{"team_alias": "insights", "metadata": map[string]interface{}{"department": "platform"}},
	)
	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err == nil {
		t.Fatal("expected error on 500 from PATCH")
	}
	if legacyCalled {
		t.Error("fallback POST /team/update should not be called on 500")
	}
}

func TestTeamPatchReplacingLoggingCallbacksWithLegacyMetadataLogging(t *testing.T) {
	var patchPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPatch && r.URL.Path == "/team/team-1":
			_ = json.NewDecoder(r.Body).Decode(&patchPayload)
			w.Write([]byte(`{"team_id":"team-1"}`))
		case r.URL.Path == endpointTeamInfo:
			w.Write([]byte(`{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"insights","metadata":{"logging":[{"callback_name":"langfuse","callback_type":"success"}]}}}`))
		case r.URL.Path == endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_alias": "insights",
		loggingCallbackAttr: []interface{}{
			map[string]interface{}{
				"callback_name": "langfuse",
				"callback_type": "success",
			},
		},
	})
	priorData.SetId("team-1")
	prior := priorData.State()
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"metadata":   map[string]interface{}{"logging": "[]"},
	})
	diff, err := res.Diff(context.Background(), prior, config, nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}

	if err := resourceLiteLLMTeamUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}

	want := map[string]interface{}{"logging": "[]"}
	if got := patchPayload["metadata"]; !reflect.DeepEqual(got, want) {
		t.Errorf("PATCH metadata = %#v, want %#v", got, want)
	}
}

func teamRawConfigWithNulls(res *schema.Resource, overrides map[string]cty.Value) cty.Value {
	attrTypes := res.CoreConfigSchema().ImpliedType().AttributeTypes()
	vals := make(map[string]cty.Value, len(attrTypes))
	for name, ty := range attrTypes {
		if v, ok := overrides[name]; ok {
			vals[name] = v
		} else {
			vals[name] = cty.NullVal(ty)
		}
	}
	return cty.ObjectVal(vals)
}

func TestTeamCreateAndUpdateSendsExplicitZeroLimits(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"tpm_limit": 0,
			"rpm_limit": 0,
			"max_budget": 0,
			"soft_budget": 0,
			"team_member_budget": 0,
			"team_member_rpm_limit": 0,
			"team_member_tpm_limit": 0
		}
	}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	client := NewClient(srv.URL, "test-key", true)
	zeroRaw := map[string]interface{}{
		"team_id":               "team-1",
		"team_alias":            "eng",
		"tpm_limit":             0,
		"rpm_limit":             0,
		"max_budget":            0.0,
		"soft_budget":           0.0,
		"team_member_budget":    0.0,
		"team_member_rpm_limit": 0,
		"team_member_tpm_limit": 0,
	}
	zeroCty := teamRawConfigWithNulls(res, map[string]cty.Value{
		"team_id":               cty.StringVal("team-1"),
		"team_alias":            cty.StringVal("eng"),
		"tpm_limit":             cty.NumberIntVal(0),
		"rpm_limit":             cty.NumberIntVal(0),
		"max_budget":            cty.NumberFloatVal(0),
		"soft_budget":           cty.NumberFloatVal(0),
		"team_member_budget":    cty.NumberFloatVal(0),
		"team_member_rpm_limit": cty.NumberIntVal(0),
		"team_member_tpm_limit": cty.NumberIntVal(0),
	})

	diff, err := res.Diff(context.Background(), nil, terraform.NewResourceConfigRaw(zeroRaw), client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	diff.RawConfig = zeroCty
	if _, diags := res.Apply(context.Background(), nil, diff, client); diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}
	for _, field := range []string{
		"tpm_limit", "rpm_limit", "max_budget", "soft_budget",
		"team_member_budget", "team_member_rpm_limit", "team_member_tpm_limit",
	} {
		got, ok := captured[field]
		if !ok || got != float64(0) {
			t.Errorf("create payload %s = %v (present=%v), want 0", field, got, ok)
		}
	}

	captured = nil
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_id":               "team-1",
		"team_alias":            "eng",
		"tpm_limit":             1000,
		"rpm_limit":             10,
		"max_budget":            50.0,
		"soft_budget":           25.0,
		"team_member_budget":    5.0,
		"team_member_rpm_limit": 10,
		"team_member_tpm_limit": 200,
	})
	priorData.SetId("team-1")
	updateDiff, err := res.Diff(context.Background(), priorData.State(), terraform.NewResourceConfigRaw(zeroRaw), client)
	if err != nil {
		t.Fatalf("update diff failed: %v", err)
	}
	updateDiff.RawConfig = zeroCty
	if _, diags := res.Apply(context.Background(), priorData.State(), updateDiff, client); diags.HasError() {
		t.Fatalf("update apply failed: %v", diags)
	}
	for _, field := range []string{
		"tpm_limit", "rpm_limit", "max_budget", "soft_budget",
		"team_member_budget", "team_member_rpm_limit", "team_member_tpm_limit",
	} {
		got, ok := captured[field]
		if !ok || got != float64(0) {
			t.Errorf("update payload %s = %v (present=%v), want 0", field, got, ok)
		}
	}
}

func TestTeamUpdateClearsLimitsViaClearFields(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"tpm_limit": null,
			"rpm_limit": null,
			"max_budget": null,
			"soft_budget": null,
			"budget_duration": null,
			"budget_limits": [],
			"models": [],
			"team_member_budget": null,
			"team_member_budget_duration": null,
			"team_member_rpm_limit": null,
			"team_member_tpm_limit": null,
			"team_member_key_duration": "",
			"model_rpm_limit": {},
			"model_tpm_limit": {}
		}
	}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	client := NewClient(srv.URL, "test-key", true)
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_id":                      "team-1",
		"team_alias":                   "eng",
		"tpm_limit":                    1000,
		"rpm_limit":                    10,
		"max_budget":                   50.0,
		"soft_budget":                  25.0,
		"budget_duration":              "30d",
		"budget_limits":                []interface{}{map[string]interface{}{"budget_duration": "1d", "max_budget": 10.0}},
		"models":                       []interface{}{"gpt-4o-mini"},
		"team_member_budget":           5.0,
		"team_member_budget_duration":  "7d",
		"team_member_rpm_limit":        10,
		"team_member_tpm_limit":        200,
		"team_member_key_duration":     "14d",
		"team_member_model_max_budget": `{"gpt-4o-mini": {"budget_limit": 5, "time_period": "1d"}}`,
		"model_rpm_limit":              map[string]interface{}{"gpt-4o-mini": 10},
		"model_tpm_limit":              map[string]interface{}{"gpt-4o-mini": 500},
	})
	priorData.SetId("team-1")

	allClearable := make([]interface{}, len(teamClearableFieldOrder))
	allClearableCty := make([]cty.Value, len(teamClearableFieldOrder))
	for i, f := range teamClearableFieldOrder {
		allClearable[i] = f
		allClearableCty[i] = cty.StringVal(f)
	}
	clearCfg := map[string]interface{}{
		"team_id":      "team-1",
		"team_alias":   "eng",
		"clear_fields": allClearable,
	}
	diff, err := res.Diff(context.Background(), priorData.State(), terraform.NewResourceConfigRaw(clearCfg), client)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	diff.RawConfig = teamRawConfigWithNulls(res, map[string]cty.Value{
		"team_id":      cty.StringVal("team-1"),
		"team_alias":   cty.StringVal("eng"),
		"clear_fields": cty.SetVal(allClearableCty),
	})
	nextState, diags := res.Apply(context.Background(), priorData.State(), diff, client)
	if diags.HasError() {
		t.Fatalf("apply failed: %v", diags)
	}

	for _, field := range []string{
		"tpm_limit", "rpm_limit", "max_budget", "soft_budget", "budget_duration",
		"team_member_budget", "team_member_budget_duration", "team_member_rpm_limit", "team_member_tpm_limit",
	} {
		got, ok := captured[field]
		if !ok || got != nil {
			t.Errorf("payload %s = %v (present=%v), want explicit null", field, got, ok)
		}
	}
	for _, field := range []string{"budget_limits", "models"} {
		got, ok := captured[field]
		if !ok || !reflect.DeepEqual(got, []interface{}{}) {
			t.Errorf("payload %s = %v (present=%v), want []", field, got, ok)
		}
	}
	for _, field := range []string{"model_rpm_limit", "model_tpm_limit", "team_member_model_max_budget"} {
		got, ok := captured[field]
		if !ok || !reflect.DeepEqual(got, map[string]interface{}{}) {
			t.Errorf("payload %s = %v (present=%v), want {}", field, got, ok)
		}
	}
	if got, ok := captured["team_member_key_duration"]; !ok || got != "" {
		t.Errorf("payload team_member_key_duration = %v (present=%v), want empty string", got, ok)
	}

	followUp, err := res.Diff(context.Background(), nextState, terraform.NewResourceConfigRaw(clearCfg), client)
	if err != nil {
		t.Fatalf("follow-up diff failed: %v", err)
	}
	if followUp != nil && !followUp.Empty() {
		t.Fatalf("expected empty plan after clear, got %v", followUp)
	}
}

func TestTeamOmittedLimitsPreserveUIManagedValuesWithNoDiff(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng-v2",
			"tpm_limit": 1000,
			"rpm_limit": 10,
			"max_budget": 50.0,
			"soft_budget": 25.0,
			"budget_duration": "30d",
			"models": ["gpt-4o-mini"],
			"model_rpm_limit": {"gpt-4o-mini": 10}
		}
	}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	client := NewClient(srv.URL, "test-key", true)
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_id":    "team-1",
		"team_alias": "eng",
	})
	priorData.SetId("team-1")
	if err := resourceLiteLLMTeamRead(priorData, client); err != nil {
		t.Fatalf("refresh read failed: %v", err)
	}
	priorData.Set("team_alias", "eng")

	unchangedDiff, err := res.Diff(context.Background(), priorData.State(), terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_id":    "team-1",
		"team_alias": "eng",
	}), client)
	if err != nil {
		t.Fatalf("unchanged diff failed: %v", err)
	}
	if unchangedDiff != nil && !unchangedDiff.Empty() {
		t.Fatalf("expected no diff when UI-managed limits are omitted, got %v", unchangedDiff)
	}

	aliasUpdateCfg := map[string]interface{}{
		"team_id":    "team-1",
		"team_alias": "eng-v2",
	}
	updateDiff, err := res.Diff(context.Background(), priorData.State(), terraform.NewResourceConfigRaw(aliasUpdateCfg), client)
	if err != nil {
		t.Fatalf("alias update diff failed: %v", err)
	}
	updateDiff.RawConfig = teamRawConfigWithNulls(res, map[string]cty.Value{
		"team_id":    cty.StringVal("team-1"),
		"team_alias": cty.StringVal("eng-v2"),
	})
	if _, diags := res.Apply(context.Background(), priorData.State(), updateDiff, client); diags.HasError() {
		t.Fatalf("alias update apply failed: %v", diags)
	}
	for _, field := range []string{
		"tpm_limit", "rpm_limit", "max_budget", "soft_budget", "budget_duration", "models", "model_rpm_limit",
	} {
		if _, present := captured[field]; present {
			t.Errorf("omitted field %s should not be sent in /team/update payload, got %v", field, captured[field])
		}
	}
}

func TestTeamClearFieldsRejectsUnknownField(t *testing.T) {
	res := ResourceLiteLLMTeam()
	diags := res.Validate(terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias":   "eng",
		"clear_fields": []interface{}{"not_a_real_field"},
	}))
	if !diags.HasError() {
		t.Error("expected validation error for unknown clear_fields entry")
	}
}

func TestTeamReadClearsNullLimitsFromState(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"tpm_limit": null,
			"rpm_limit": null,
			"max_budget": null,
			"budget_duration": null,
			"models": null,
			"team_member_budget": null,
			"team_member_budget_duration": null,
			"team_member_rpm_limit": null,
			"team_member_tpm_limit": null,
			"team_member_key_duration": null,
			"model_rpm_limit": null,
			"model_tpm_limit": null
		}
	}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias":                  "eng",
		"tpm_limit":                   1000,
		"rpm_limit":                   10,
		"max_budget":                  50.0,
		"budget_duration":             "30d",
		"models":                      []interface{}{"gpt-4o-mini"},
		"team_member_budget":          5.0,
		"team_member_budget_duration": "7d",
		"team_member_rpm_limit":       10,
		"team_member_tpm_limit":       200,
		"team_member_key_duration":    "14d",
		"model_rpm_limit":             map[string]interface{}{"gpt-4o-mini": 10},
		"model_tpm_limit":             map[string]interface{}{"gpt-4o-mini": 500},
	})
	d.SetId("team-1")

	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if got := d.Get("tpm_limit").(int); got != 0 {
		t.Errorf("tpm_limit = %d, want 0", got)
	}
	if got := d.Get("rpm_limit").(int); got != 0 {
		t.Errorf("rpm_limit = %d, want 0", got)
	}
	if got := d.Get("max_budget").(float64); got != 0 {
		t.Errorf("max_budget = %v, want 0", got)
	}
	if got := d.Get("budget_duration").(string); got != "" {
		t.Errorf("budget_duration = %q, want empty", got)
	}
	if got := d.Get("models").([]interface{}); len(got) != 0 {
		t.Errorf("models = %v, want empty", got)
	}
	if got := d.Get("team_member_budget").(float64); got != 0 {
		t.Errorf("team_member_budget = %v, want 0", got)
	}
	if got := d.Get("team_member_budget_duration").(string); got != "" {
		t.Errorf("team_member_budget_duration = %q, want empty", got)
	}
	if got := d.Get("team_member_rpm_limit").(int); got != 0 {
		t.Errorf("team_member_rpm_limit = %d, want 0", got)
	}
	if got := d.Get("team_member_tpm_limit").(int); got != 0 {
		t.Errorf("team_member_tpm_limit = %d, want 0", got)
	}
	if got := d.Get("team_member_key_duration").(string); got != "" {
		t.Errorf("team_member_key_duration = %q, want empty", got)
	}
	if got := d.Get("model_rpm_limit").(map[string]interface{}); len(got) != 0 {
		t.Errorf("model_rpm_limit = %v, want empty", got)
	}
	if got := d.Get("model_tpm_limit").(map[string]interface{}); len(got) != 0 {
		t.Errorf("model_tpm_limit = %v, want empty", got)
	}
}

func TestTeamReadMapsMemberLimitsFromBudgetTableAndMetadata(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"metadata": {
				"department": "platform",
				"team_member_key_duration": "14d"
			},
			"team_member_budget_table": {
				"max_budget": 25.5,
				"budget_duration": "30d",
				"rpm_limit": 40,
				"tpm_limit": 5000
			}
		}
	}`)
	defer srv.Close()

	d := newTeamResourceData(t, map[string]interface{}{
		"team_alias": "eng",
		"metadata":   map[string]interface{}{"department": "platform"},
	})
	d.SetId("team-1")

	if err := resourceLiteLLMTeamRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if got := d.Get("team_member_budget").(float64); got != 25.5 {
		t.Errorf("team_member_budget = %v, want 25.5", got)
	}
	if got := d.Get("team_member_budget_duration").(string); got != "30d" {
		t.Errorf("team_member_budget_duration = %q, want 30d", got)
	}
	if got := d.Get("team_member_rpm_limit").(int); got != 40 {
		t.Errorf("team_member_rpm_limit = %d, want 40", got)
	}
	if got := d.Get("team_member_tpm_limit").(int); got != 5000 {
		t.Errorf("team_member_tpm_limit = %d, want 5000", got)
	}
	if got := d.Get("team_member_key_duration").(string); got != "14d" {
		t.Errorf("team_member_key_duration = %q, want 14d", got)
	}
	meta := d.Get("metadata").(map[string]interface{})
	if _, leaked := meta["team_member_key_duration"]; leaked {
		t.Errorf("metadata leaked team_member_key_duration: %v", meta)
	}
	if meta["department"] != "platform" {
		t.Errorf("metadata department = %v, want platform", meta["department"])
	}

	dDeclared := newTeamResourceData(t, map[string]interface{}{
		"team_alias": "eng",
		"metadata":   map[string]interface{}{"department": "platform", "team_member_key_duration": "14d"},
	})
	dDeclared.SetId("team-1")
	if err := resourceLiteLLMTeamRead(dDeclared, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read with declared metadata failed: %v", err)
	}
	declaredMeta := dDeclared.Get("metadata").(map[string]interface{})
	if declaredMeta["team_member_key_duration"] != "14d" {
		t.Errorf("declared metadata team_member_key_duration = %v, want 14d", declaredMeta["team_member_key_duration"])
	}
}

func TestTeamUpdateMetadataPreservesOmittedModelLimitsAndKeyDuration(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{
		"team_id": "team-1",
		"team_info": {
			"team_id": "team-1",
			"team_alias": "eng",
			"metadata": {
				"department": "old",
				"model_rpm_limit": {"gpt-4": 60},
				"model_tpm_limit": {"gpt-4": 60000},
				"team_member_key_duration": "7d"
			}
		}
	}`)
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	client := NewClient(srv.URL, "test-key", true)
	priorData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"team_alias":               "eng",
		"metadata":                 map[string]interface{}{"department": "old"},
		"model_rpm_limit":          map[string]interface{}{"gpt-4": 60},
		"model_tpm_limit":          map[string]interface{}{"gpt-4": 60000},
		"team_member_key_duration": "7d",
	})
	priorData.SetId("team-1")
	prior := priorData.State()

	updateCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "eng",
		"metadata":   map[string]interface{}{"department": "new"},
	})
	diff, err := res.Diff(context.Background(), prior, updateCfg, client)
	if err != nil {
		t.Fatalf("update diff failed: %v", err)
	}
	diff.RawConfig = teamRawConfigWithNulls(res, map[string]cty.Value{
		"team_alias": cty.StringVal("eng"),
		"metadata":   cty.MapVal(map[string]cty.Value{"department": cty.StringVal("new")}),
	})
	if _, diags := res.Apply(context.Background(), prior, diff, client); diags.HasError() {
		t.Fatalf("update apply failed: %v", diags)
	}

	meta, ok := captured["metadata"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected metadata map in payload, got %#v", captured["metadata"])
	}
	if meta["department"] != "new" {
		t.Errorf("metadata.department = %v, want new", meta["department"])
	}
	if !reflect.DeepEqual(meta["model_rpm_limit"], map[string]interface{}{"gpt-4": float64(60)}) {
		t.Errorf("metadata.model_rpm_limit = %#v, want preserved gpt-4:60", meta["model_rpm_limit"])
	}
	if !reflect.DeepEqual(meta["model_tpm_limit"], map[string]interface{}{"gpt-4": float64(60000)}) {
		t.Errorf("metadata.model_tpm_limit = %#v, want preserved gpt-4:60000", meta["model_tpm_limit"])
	}
	if meta["team_member_key_duration"] != "7d" {
		t.Errorf("metadata.team_member_key_duration = %v, want preserved 7d", meta["team_member_key_duration"])
	}

	captured = nil
	clearCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias":   "eng",
		"metadata":     map[string]interface{}{"department": "cleared"},
		"clear_fields": []interface{}{"model_rpm_limit", "team_member_key_duration"},
	})
	clearDiff, err := res.Diff(context.Background(), prior, clearCfg, client)
	if err != nil {
		t.Fatalf("clear diff failed: %v", err)
	}
	clearDiff.RawConfig = teamRawConfigWithNulls(res, map[string]cty.Value{
		"team_alias":   cty.StringVal("eng"),
		"metadata":     cty.MapVal(map[string]cty.Value{"department": cty.StringVal("cleared")}),
		"clear_fields": cty.SetVal([]cty.Value{cty.StringVal("model_rpm_limit"), cty.StringVal("team_member_key_duration")}),
	})
	if _, diags := res.Apply(context.Background(), prior, clearDiff, client); diags.HasError() {
		t.Fatalf("clear apply failed: %v", diags)
	}
	clearMeta := captured["metadata"].(map[string]interface{})
	if _, stillThere := clearMeta["model_rpm_limit"]; stillThere {
		t.Errorf("cleared model_rpm_limit should be dropped from metadata, got %#v", clearMeta)
	}
	if _, stillThere := clearMeta["team_member_key_duration"]; stillThere {
		t.Errorf("cleared team_member_key_duration should be dropped from metadata, got %#v", clearMeta)
	}
	if !reflect.DeepEqual(clearMeta["model_tpm_limit"], map[string]interface{}{"gpt-4": float64(60000)}) {
		t.Errorf("unlisted model_tpm_limit should stay preserved in metadata, got %#v", clearMeta["model_tpm_limit"])
	}
}

func TestTeamRouterSettingsFallbacksLifecyclePreservesOtherSettings(t *testing.T) {
	var captured map[string]interface{}
	serverAlias := "insights"
	serverRouterSettings := map[string]interface{}{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case endpointTeamNew, endpointTeamUpdate:
			var payload map[string]interface{}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Errorf("decode team payload: %v", err)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			captured = payload
			if alias, ok := payload["team_alias"].(string); ok {
				serverAlias = alias
			}
			if rs, ok := payload["router_settings"].(map[string]interface{}); ok {
				serverRouterSettings = rs
			}
			w.Write([]byte(`{}`))
		case endpointTeamInfo:
			if err := json.NewEncoder(w).Encode(map[string]interface{}{
				"team_id": "team-1",
				"team_info": map[string]interface{}{
					"team_id":         "team-1",
					"team_alias":      serverAlias,
					"router_settings": serverRouterSettings,
				},
			}); err != nil {
				t.Errorf("encode team info: %v", err)
			}
		case endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	res := ResourceLiteLLMTeam()

	initial := []interface{}{
		map[string]interface{}{
			"model":           "gpt-4",
			"fallback_models": []interface{}{"gpt-4o", "claude-3-5-sonnet"},
		},
	}
	config := func(alias string, fallbacks ...interface{}) map[string]interface{} {
		raw := map[string]interface{}{"team_id": "team-1", "team_alias": alias}
		if len(fallbacks) > 0 {
			raw["router_settings_fallbacks"] = fallbacks
		}
		return raw
	}
	plan := func(d *schema.ResourceData, raw map[string]interface{}) *terraform.InstanceDiff {
		t.Helper()
		diff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(raw), client)
		if err != nil {
			t.Fatalf("diff failed: %v", err)
		}
		return diff
	}
	applyUpdate := func(d *schema.ResourceData, raw map[string]interface{}) *schema.ResourceData {
		t.Helper()
		diff := plan(d, raw)
		if diff == nil || diff.Empty() {
			t.Fatal("expected a non-empty diff")
		}
		next, err := schema.InternalMap(res.Schema).Data(d.State(), diff)
		if err != nil {
			t.Fatalf("data failed: %v", err)
		}
		if err := resourceLiteLLMTeamUpdate(next, client); err != nil {
			t.Fatalf("update failed: %v", err)
		}
		return next
	}

	d := newTeamResourceData(t, config("insights", initial...))
	if err := resourceLiteLLMTeamCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	wantCreateRS := map[string]interface{}{
		"fallbacks": []interface{}{
			map[string]interface{}{"gpt-4": []interface{}{"gpt-4o", "claude-3-5-sonnet"}},
		},
	}
	if got := captured["router_settings"]; !reflect.DeepEqual(got, wantCreateRS) {
		t.Fatalf("create router_settings = %#v, want %#v", got, wantCreateRS)
	}
	if diff := plan(d, config("insights", initial...)); diff != nil && !diff.Empty() {
		t.Fatalf("expected no diff after create, got %v", diff)
	}

	serverRouterSettings["num_retries"] = float64(3)
	serverRouterSettings["model_group_alias"] = map[string]interface{}{"fast": "gpt-4o-mini"}
	serverRouterSettings["fallbacks"] = []interface{}{
		map[string]interface{}{"gpt-4": []interface{}{"out-of-band-model"}},
	}

	if err := resourceLiteLLMTeamRead(d, client); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	wantDrifted := []interface{}{
		map[string]interface{}{
			"model":           "gpt-4",
			"fallback_models": []interface{}{"out-of-band-model"},
		},
	}
	if got := d.Get("router_settings_fallbacks"); !reflect.DeepEqual(got, wantDrifted) {
		t.Fatalf("read drifted fallbacks = %#v, want %#v", got, wantDrifted)
	}

	updated := []interface{}{
		map[string]interface{}{
			"model":           "gpt-4",
			"fallback_models": []interface{}{"claude-3-5-sonnet"},
		},
		map[string]interface{}{
			"model":           "gpt-4o",
			"fallback_models": []interface{}{"gpt-4o-mini"},
		},
	}
	d = applyUpdate(d, config("insights", updated...))
	wantUpdateRS := map[string]interface{}{
		"num_retries":       float64(3),
		"model_group_alias": map[string]interface{}{"fast": "gpt-4o-mini"},
		"fallbacks": []interface{}{
			map[string]interface{}{"gpt-4": []interface{}{"claude-3-5-sonnet"}},
			map[string]interface{}{"gpt-4o": []interface{}{"gpt-4o-mini"}},
		},
	}
	if got := captured["router_settings"]; !reflect.DeepEqual(got, wantUpdateRS) {
		t.Fatalf("update router_settings = %#v, want %#v", got, wantUpdateRS)
	}

	d = applyUpdate(d, config("insights-renamed", updated...))
	if _, sent := captured["router_settings"]; sent {
		t.Fatalf("unrelated update sent router_settings: %#v", captured["router_settings"])
	}

	d = applyUpdate(d, config("insights-renamed"))
	wantClearedRS := map[string]interface{}{
		"num_retries":       float64(3),
		"model_group_alias": map[string]interface{}{"fast": "gpt-4o-mini"},
	}
	if got := captured["router_settings"]; !reflect.DeepEqual(got, wantClearedRS) {
		t.Fatalf("clear router_settings = %#v, want %#v", got, wantClearedRS)
	}
	if diff := plan(d, config("insights-renamed")); diff != nil && !diff.Empty() {
		t.Fatalf("expected no diff after clearing fallbacks, got %v", diff)
	}
}

func TestTeamCreateOmitsRouterSettingsWhenFallbacksUnset(t *testing.T) {
	var captured map[string]interface{}
	srv := newTeamTestServer(t, &captured, `{"team_id":"team-1","team_info":{"team_id":"team-1","team_alias":"insights"}}`)
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, ResourceLiteLLMTeam().Schema, map[string]interface{}{
		"team_alias": "insights",
	})
	if err := resourceLiteLLMTeamCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if _, sent := captured["router_settings"]; sent {
		t.Fatalf("create unexpectedly sent router_settings: %#v", captured["router_settings"])
	}
}

func TestTeamRouterSettingsFallbacksUpdateAbortsWhenTeamInfoFails(t *testing.T) {
	updateCalled := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case endpointTeamInfo:
			w.WriteHeader(http.StatusInternalServerError)
		case endpointTeamUpdate:
			updateCalled = true
			w.Write([]byte(`{}`))
		}
	}))
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	prior := &terraform.InstanceState{ID: "team-1", Attributes: map[string]string{
		"team_alias": "insights",
	}}
	config := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"router_settings_fallbacks": []interface{}{
			map[string]interface{}{
				"model":           "gpt-4",
				"fallback_models": []interface{}{"gpt-4o"},
			},
		},
	})
	client := NewClient(srv.URL, "test-key", true)
	diff, err := res.Diff(context.Background(), prior, config, client)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	if _, diags := res.Apply(context.Background(), prior, diff, client); !diags.HasError() {
		t.Fatal("expected update to fail when /team/info returns 500")
	}
	if updateCalled {
		t.Fatal("/team/update was called despite /team/info failure")
	}
}

func TestTeamRouterSettingsFallbacksValidationRejectsDuplicatesAndSelfFallback(t *testing.T) {
	duplicateCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"router_settings_fallbacks": []interface{}{
			map[string]interface{}{"model": "gpt-4", "fallback_models": []interface{}{"gpt-4o"}},
			map[string]interface{}{"model": "gpt-4", "fallback_models": []interface{}{"claude-3-5-sonnet"}},
		},
	})
	if _, err := ResourceLiteLLMTeam().Diff(context.Background(), nil, duplicateCfg, nil); err == nil {
		t.Error("plan accepted duplicate model in router_settings_fallbacks")
	}

	selfFallbackCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
		"router_settings_fallbacks": []interface{}{
			map[string]interface{}{"model": "gpt-4", "fallback_models": []interface{}{"gpt-4o", "gpt-4"}},
		},
	})
	if _, err := ResourceLiteLLMTeam().Diff(context.Background(), nil, selfFallbackCfg, nil); err == nil {
		t.Error("plan accepted model listing itself in fallback_models")
	}
}

func TestTeamReadPreservesUndeclaredRouterSettingsFallbacks(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case endpointTeamInfo:
			w.Write([]byte(`{
				"team_id": "team-1",
				"team_info": {
					"team_id": "team-1",
					"team_alias": "insights",
					"router_settings": {
						"num_retries": 2,
						"fallbacks": [{"gpt-4": ["gpt-4o"]}]
					}
				}
			}`))
		case endpointTeamPermissionsList:
			w.Write([]byte(`{"team_id":"team-1","team_member_permissions":[],"all_available_permissions":[]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	res := ResourceLiteLLMTeam()
	client := NewClient(srv.URL, "test-key", true)
	d := newTeamResourceData(t, map[string]interface{}{
		"team_id":    "team-1",
		"team_alias": "insights",
	})
	d.SetId("team-1")
	if err := resourceLiteLLMTeamRead(d, client); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if got := d.Get("router_settings_fallbacks").([]interface{}); len(got) != 0 {
		t.Fatalf("read imported undeclared fallbacks into state: %#v", got)
	}
	cfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"team_alias": "insights",
	})
	diff, err := res.Diff(context.Background(), d.State(), cfg, client)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	if diff != nil && !diff.Empty() {
		t.Fatalf("expected no diff for undeclared fallbacks, got %v", diff)
	}
}
