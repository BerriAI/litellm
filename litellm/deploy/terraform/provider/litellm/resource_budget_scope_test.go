package litellm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

const budgetScopeTestBody = `{"scope_id":"scope-2","budget_id":"budget-1","match":{"team_id":["team-a"],"ai_tool":["codex"],"org_id":null,"user_id":null},"group_by":["user_id"],"max_budget":25.0,"budget_duration":"1mo","spend":3.5,"by_user":{"alice":3.5},"resets_at":"2027-01-01T00:00:00+00:00"}`

func budgetScopeTestServer(t *testing.T, path string, captured *map[string]interface{}) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != path {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if captured != nil {
			if err := json.NewDecoder(r.Body).Decode(captured); err != nil {
				t.Errorf("decode payload: %v", err)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(budgetScopeTestBody))
	}))
}

func TestBudgetScopeCreateSendsMatchAndLimits(t *testing.T) {
	var sent map[string]interface{}
	srv := budgetScopeTestServer(t, endpointBudgetScopeNew, &sent)
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMBudgetScope().Schema, map[string]interface{}{
		"team_id":         "team-a",
		"ai_tools":        []interface{}{"codex"},
		"per_member":      true,
		"max_budget":      25.0,
		"budget_duration": "1mo",
	})
	if err := resourceLiteLLMBudgetScopeCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	match, ok := sent["match"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected match object, got %v", sent)
	}
	if got := match["team_id"].([]interface{}); len(got) != 1 || got[0] != "team-a" {
		t.Fatalf("team_id not sent as a one-item list, got %v", match["team_id"])
	}
	if got := match["ai_tool"].([]interface{}); len(got) != 1 || got[0] != "codex" {
		t.Fatalf("ai_tools not sent as ai_tool, got %v", match["ai_tool"])
	}
	if _, present := match["user_id"]; present {
		t.Fatalf("unset user_ids must not narrow the match, got %v", match)
	}
	if got := sent["group_by"].([]interface{}); len(got) != 1 || got[0] != "user_id" {
		t.Fatalf("per_member must group by user_id, got %v", sent["group_by"])
	}
	if sent["max_budget"] != 25.0 || sent["budget_duration"] != "1mo" {
		t.Fatalf("limits not sent, got %v", sent)
	}
	if _, present := sent["budget_id"]; present {
		t.Fatalf("budget_id must be omitted when limits are configured, got %v", sent)
	}
	if d.Id() != "scope-2" || d.Get("budget_id") != "budget-1" || !d.Get("per_member").(bool) {
		t.Fatalf("state not populated from response: id=%q budget_id=%v", d.Id(), d.Get("budget_id"))
	}
}

func TestBudgetScopeCreateRequiresBudgetOrLimits(t *testing.T) {
	d := schema.TestResourceDataRaw(t, resourceLiteLLMBudgetScope().Schema, map[string]interface{}{
		"team_id":    "team-a",
		"max_budget": 25.0,
	})
	if err := resourceLiteLLMBudgetScopeCreate(d, NewClient("http://127.0.0.1:0", "<API_KEY>", true)); err == nil {
		t.Fatal("expected an error when budget_duration is missing and no budget_id is set")
	}
}

func TestBudgetScopeUpdateSendsOnlyChangedLimitsAndAdoptsNewID(t *testing.T) {
	var sent map[string]interface{}
	srv := budgetScopeTestServer(t, endpointBudgetScopeUpdate, &sent)
	defer srv.Close()

	res := resourceLiteLLMBudgetScope()
	config := map[string]interface{}{
		"team_id":         "team-a",
		"max_budget":      25.0,
		"budget_duration": "1mo",
	}
	priorData := schema.TestResourceDataRaw(t, res.Schema, config)
	priorData.SetId("scope-1")
	priorData.Set("budget_id", "budget-1")
	prior := priorData.State()

	config["ai_tools"] = []interface{}{"codex"}
	config["per_member"] = true
	diff, err := res.Diff(context.Background(), prior, terraform.NewResourceConfigRaw(config), nil)
	if err != nil {
		t.Fatalf("diff failed: %v", err)
	}
	d, err := schema.InternalMap(res.Schema).Data(prior, diff)
	if err != nil {
		t.Fatalf("data failed: %v", err)
	}

	if err := resourceLiteLLMBudgetScopeUpdate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if sent["scope_id"] != "scope-1" {
		t.Fatalf("update must target the current scope, got %v", sent["scope_id"])
	}
	for _, field := range []string{"max_budget", "budget_duration", "budget_id"} {
		if _, present := sent[field]; present {
			t.Fatalf("unchanged %s must not be sent, got %v", field, sent)
		}
	}
	if d.Id() != "scope-2" {
		t.Fatalf("expected the rematched scope ID from the response, got %q", d.Id())
	}
}

func TestBudgetScopeReadRemovesMissingScope(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("scope_id") != "scope-1" {
			t.Errorf("scope_id not passed, got %q", r.URL.RawQuery)
		}
		w.WriteHeader(http.StatusNotFound)
		w.Write([]byte(`{"detail":"Budget scope not found."}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMBudgetScope().Schema, map[string]interface{}{"team_id": "team-a"})
	d.SetId("scope-1")
	if err := resourceLiteLLMBudgetScopeRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if d.Id() != "" {
		t.Fatalf("missing scope must be removed from state, id is %q", d.Id())
	}
}

func TestBudgetScopeDeleteSendsScopeID(t *testing.T) {
	var sent map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != endpointBudgetScopeDelete {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		json.NewDecoder(r.Body).Decode(&sent)
		w.Write([]byte(`1`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMBudgetScope().Schema, map[string]interface{}{"team_id": "team-a"})
	d.SetId("scope-1")
	if err := resourceLiteLLMBudgetScopeDelete(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("delete failed: %v", err)
	}
	if ids := sent["scope_ids"].([]interface{}); len(ids) != 1 || ids[0] != "scope-1" {
		t.Fatalf("expected scope_ids [scope-1], got %v", sent["scope_ids"])
	}
}

func TestBudgetScopesDataSourceFiltersAndMapsSpend(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != endpointBudgetScopeList || r.URL.Query().Get("team_id") != "team-a" {
			t.Errorf("unexpected request: %s", r.URL.String())
		}
		w.Write([]byte("[" + budgetScopeTestBody + "]"))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, dataSourceLiteLLMBudgetScopes().Schema, map[string]interface{}{"team_id": "team-a"})
	if err := dataSourceLiteLLMBudgetScopesRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if d.Get("ids.0") != "scope-2" || d.Get("scopes.0.ai_tools.0") != "codex" {
		t.Fatalf("scope not mapped, got ids=%v", d.Get("ids"))
	}
	if d.Get("scopes.0.by_user.alice") != 3.5 || d.Get("scopes.0.spend") != 3.5 {
		t.Fatalf("spend not mapped, got %v", d.Get("scopes.0.by_user"))
	}
}
