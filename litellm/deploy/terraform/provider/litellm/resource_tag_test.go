package litellm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func tagInfoBody(name string) string {
	return `{"` + name + `": {
		"name": "` + name + `",
		"description": "Production traffic",
		"models": ["model-1", "model-2"],
		"created_at": "2026-01-01T00:00:00",
		"updated_at": "2026-01-02T00:00:00",
		"created_by": "admin",
		"litellm_budget_table": {
			"budget_id": "bud-1",
			"max_budget": 50.5,
			"soft_budget": 40.0,
			"max_parallel_requests": 5,
			"tpm_limit": 1000,
			"rpm_limit": 100,
			"budget_duration": "30d"
		}
	}}`
}

func TestResourceLiteLLMTagCreate(t *testing.T) {
	var createPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/tag/new":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Errorf("failed to decode create payload: %v", err)
			}
			w.Write([]byte(`{"message": "created"}`))
		case "/tag/info":
			w.Write([]byte(tagInfoBody("prod")))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{
		"name":             "prod",
		"description":      "Production traffic",
		"models":           []interface{}{"model-1", "model-2"},
		"max_budget":       50.5,
		"tpm_limit":        1000,
		"model_max_budget": `{"gpt-4": {"budget_limit": 10}}`,
	})

	if err := resourceLiteLLMTagCreate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	if d.Id() != "prod" {
		t.Fatalf("expected ID 'prod', got %q", d.Id())
	}
	if createPayload["name"] != "prod" {
		t.Errorf("expected payload name 'prod', got %v", createPayload["name"])
	}
	if createPayload["description"] != "Production traffic" {
		t.Errorf("expected payload description, got %v", createPayload["description"])
	}
	if !reflect.DeepEqual(createPayload["models"], []interface{}{"model-1", "model-2"}) {
		t.Errorf("expected payload models, got %v", createPayload["models"])
	}
	if createPayload["max_budget"] != 50.5 {
		t.Errorf("expected payload max_budget 50.5, got %v", createPayload["max_budget"])
	}
	if createPayload["tpm_limit"] != float64(1000) {
		t.Errorf("expected payload tpm_limit 1000, got %v", createPayload["tpm_limit"])
	}
	modelMaxBudget, ok := createPayload["model_max_budget"].(map[string]interface{})
	if !ok || modelMaxBudget["gpt-4"] == nil {
		t.Errorf("expected model_max_budget sent as JSON object, got %v", createPayload["model_max_budget"])
	}
	if got := d.Get("budget_id").(string); got != "bud-1" {
		t.Errorf("expected budget_id 'bud-1' from read, got %q", got)
	}
}

func TestResourceLiteLLMTagCreate_InvalidModelMaxBudget(t *testing.T) {
	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{
		"name":             "prod",
		"model_max_budget": "not-json",
	})

	if err := resourceLiteLLMTagCreate(d, NewClient("http://127.0.0.1:1", "test-key", true)); err == nil {
		t.Fatal("expected error for invalid model_max_budget JSON, got nil")
	}
}

func TestResourceLiteLLMTagRead(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/tag/info" {
			t.Errorf("unexpected request path: %s", r.URL.Path)
		}
		var payload map[string]interface{}
		json.NewDecoder(r.Body).Decode(&payload)
		if !reflect.DeepEqual(payload["names"], []interface{}{"prod"}) {
			t.Errorf("expected names ['prod'], got %v", payload["names"])
		}
		w.Write([]byte(tagInfoBody("prod")))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{"name": "prod"})
	d.SetId("prod")

	if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}

	checks := map[string]interface{}{
		"description":           "Production traffic",
		"budget_id":             "bud-1",
		"max_budget":            50.5,
		"soft_budget":           40.0,
		"max_parallel_requests": 5,
		"tpm_limit":             1000,
		"rpm_limit":             100,
		"budget_duration":       "30d",
	}
	for key, want := range checks {
		if got := d.Get(key); got != want {
			t.Errorf("expected %s %v, got %v", key, want, got)
		}
	}
	if !reflect.DeepEqual(d.Get("models"), []interface{}{"model-1", "model-2"}) {
		t.Errorf("expected models in state, got %v", d.Get("models"))
	}
}

func TestResourceLiteLLMTagRead_404ClearsID(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{"name": "gone"})
	d.SetId("gone")

	if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("expected nil error on 404, got: %v", err)
	}
	if d.Id() != "" {
		t.Fatalf("expected ID cleared on 404, got %q", d.Id())
	}
}

func TestResourceLiteLLMTagRead_ModelMaxBudget(t *testing.T) {
	const configured = `{"gpt-4":{"budget_duration":"1d","max_budget":10}}`
	const changed = `{"gpt-4":{"budget_duration":"1d","max_budget":77}}`
	for _, tc := range []struct {
		name, budgetTable, prior, want string
	}{
		{"changed outside Terraform", `{"model_max_budget":` + changed + `}`, configured, changed},
		{"imported", `{"model_max_budget":` + changed + `}`, "", changed},
		{"null", `{"model_max_budget":null}`, configured, ""},
		{"empty object", `{"model_max_budget":{}}`, configured, ""},
		{"omitted", `{}`, configured, ""},
		{"no budget", `null`, configured, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprintf(w, `{"prod":{"name":"prod","litellm_budget_table":%s}}`, tc.budgetTable)
			}))
			defer srv.Close()

			d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{
				"name": "prod", "model_max_budget": tc.prior,
			})
			d.SetId("prod")

			if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("read failed: %v", err)
			}
			if got := d.Get("model_max_budget"); got != tc.want {
				t.Fatalf("model_max_budget after read = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestResourceLiteLLMTagRead_BudgetID(t *testing.T) {
	for _, tc := range []struct {
		name, budgetTable, want string
	}{
		{"budget still linked", `{"budget_id":"linked-budget"}`, "linked-budget"},
		{"budget replaced outside Terraform", `{"budget_id":"other-budget"}`, "other-budget"},
		{"budget removed outside Terraform", `null`, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprintf(w, `{"prod":{"name":"prod","litellm_budget_table":%s}}`, tc.budgetTable)
			}))
			defer srv.Close()

			d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{
				"name": "prod", "budget_id": "linked-budget",
			})
			d.SetId("prod")

			if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("read failed: %v", err)
			}
			if got := d.Get("budget_id"); got != tc.want {
				t.Fatalf("budget_id after read = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestResourceLiteLLMTagRead_InlineLimitsRemovedOutsideTerraform(t *testing.T) {
	for _, tc := range []struct {
		name, budgetTable string
	}{
		{"limits cleared on the budget", `{"budget_id":"proxy-created-budget","max_budget":null,"soft_budget":null,"max_parallel_requests":null,"tpm_limit":null,"rpm_limit":null,"budget_duration":null}`},
		{"budget deleted", `null`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				fmt.Fprintf(w, `{"prod":{"name":"prod","litellm_budget_table":%s}}`, tc.budgetTable)
			}))
			defer srv.Close()

			res := resourceLiteLLMTag()
			config := map[string]interface{}{
				"name": "prod", "max_budget": 10.0, "soft_budget": 5.0, "max_parallel_requests": 3,
				"tpm_limit": 1000, "rpm_limit": 7, "budget_duration": "30d",
			}
			d := schema.TestResourceDataRaw(t, res.Schema, config)
			d.SetId("prod")
			d.Set("budget_id", "proxy-created-budget")

			if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
				t.Fatalf("read failed: %v", err)
			}
			diff, err := res.Diff(context.Background(), d.State(), terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatalf("diff failed: %v", err)
			}
			for _, key := range []string{"max_budget", "soft_budget", "max_parallel_requests", "tpm_limit", "rpm_limit", "budget_duration"} {
				if diff == nil || diff.Attributes[key] == nil {
					t.Errorf("%s was removed on the proxy and is still configured, want a planned change", key)
				}
			}
		})
	}
}

func TestResourceLiteLLMTagRead_LeavesAbsentBudgetAttributesUnset(t *testing.T) {
	for _, budgetTable := range []string{`null`, `{"budget_id":"proxy-created-budget","max_budget":null,"rpm_limit":null}`} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintf(w, `{"prod":{"name":"prod","litellm_budget_table":%s}}`, budgetTable)
		}))

		d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{"name": "prod"})
		d.SetId("prod")
		if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
			t.Fatalf("read failed: %v", err)
		}
		srv.Close()

		attrs := d.State().Attributes
		keys := []string{"max_budget", "soft_budget", "max_parallel_requests", "tpm_limit", "rpm_limit", "budget_duration", "model_max_budget"}
		if budgetTable == `null` {
			keys = append(keys, "budget_id")
		}
		for _, key := range keys {
			if value, ok := attrs[key]; ok {
				t.Errorf("budget table %s: %s in state = %q, want it unset", budgetTable, key, value)
			}
		}
	}
}

func TestResourceLiteLLMTag_PlanAfterRead(t *testing.T) {
	const configured = `{"gpt-4":{"max_budget":10.0,"budget_duration":"1d"}}`
	for _, tc := range []struct {
		name, remoteModelMaxBudget, configured string
		wantModelMaxBudgetDiff                 bool
	}{
		{"same budget in another key order and number format", `{"gpt-4":{"budget_duration":"1d","max_budget":10}}`, configured, false},
		{"budget changed outside Terraform", `{"gpt-4":{"budget_duration":"1d","max_budget":77}}`, configured, true},
		{"budget cleared outside Terraform", "", configured, true},
		{"empty object configured and no budget on the proxy", "", "{}", false},
		{"empty object configured and a budget on the proxy", `{"gpt-4":{"max_budget":77}}`, "{}", true},
		{"left out of the config and a budget on the proxy", `{"gpt-4":{"max_budget":77}}`, "", false},
		{"aliases and numeric strings the proxy rewrote on update", `{"gpt-4":{"max_budget":10,"budget_duration":"1d","rpm_limit":7}}`, `{"gpt-4":{"budget_limit":"10","time_period":"1d","rpm_limit":"7"}}`, false},
		{"aliased budget changed outside Terraform", `{"gpt-4":{"max_budget":77,"budget_duration":"1d"}}`, `{"gpt-4":{"budget_limit":"10","time_period":"1d"}}`, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res := resourceLiteLLMTag()
			prior := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
				"name": "prod", "budget_id": "proxy-created-budget", "model_max_budget": tc.remoteModelMaxBudget,
			})
			prior.SetId("prod")

			config := map[string]interface{}{"name": "prod"}
			if tc.configured != "" {
				config["model_max_budget"] = tc.configured
			}
			diff, err := res.Diff(context.Background(), prior.State(), terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatalf("diff failed: %v", err)
			}

			if got := diff != nil && diff.Attributes["model_max_budget"] != nil; got != tc.wantModelMaxBudgetDiff {
				t.Errorf("model_max_budget has diff = %v, want %v", got, tc.wantModelMaxBudgetDiff)
			}
			if diff != nil && diff.Attributes["budget_id"] != nil {
				t.Errorf("budget_id left out of the config must keep the proxy-created ID, got diff %+v", diff.Attributes["budget_id"])
			}
		})
	}
}

// The proxy wraps its internal 404 into a 500 whose detail mentions "Tags not found".
func TestResourceLiteLLMTagRead_WrappedNotFoundClearsID(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		w.Write([]byte(`{"detail": "404: Tags not found: ['gone']"}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{"name": "gone"})
	d.SetId("gone")

	if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("expected nil error on wrapped not-found, got: %v", err)
	}
	if d.Id() != "" {
		t.Fatalf("expected ID cleared on wrapped not-found, got %q", d.Id())
	}
}

func TestResourceLiteLLMTagUpdate(t *testing.T) {
	var updatePayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/tag/update":
			if err := json.NewDecoder(r.Body).Decode(&updatePayload); err != nil {
				t.Errorf("failed to decode update payload: %v", err)
			}
			w.Write([]byte(`{"message": "updated"}`))
		case "/tag/info":
			w.Write([]byte(tagInfoBody("prod")))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{
		"name":        "prod",
		"description": "Updated description",
		"rpm_limit":   200,
	})
	d.SetId("prod")

	if err := resourceLiteLLMTagUpdate(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}

	if updatePayload["name"] != "prod" {
		t.Errorf("expected update payload name 'prod', got %v", updatePayload["name"])
	}
	if updatePayload["description"] != "Updated description" {
		t.Errorf("expected updated description in payload, got %v", updatePayload["description"])
	}
	if updatePayload["rpm_limit"] != float64(200) {
		t.Errorf("expected rpm_limit 200 in payload, got %v", updatePayload["rpm_limit"])
	}
}

func tagRawConfig(attrs map[string]string) cty.Value {
	raw := map[string]cty.Value{"budget_id": cty.NullVal(cty.String), "model_max_budget": cty.NullVal(cty.String)}
	for key, value := range attrs {
		raw[key] = cty.StringVal(value)
	}
	return cty.ObjectVal(raw)
}

func TestResourceLiteLLMTagUpdate_SendsOnlyConfiguredBudgetAttributes(t *testing.T) {
	const linkedBudgetLimits = `{"gpt-4":{"budget_duration":"1d","max_budget":10}}`
	for _, tc := range []struct {
		name               string
		config             map[string]string
		wantBudgetID       interface{}
		wantModelMaxBudget interface{}
	}{
		{"neither configured", map[string]string{}, nil, nil},
		{"only budget_id configured", map[string]string{"budget_id": "shared-budget"}, "shared-budget", nil},
		{
			"model_max_budget configured", map[string]string{"model_max_budget": `{"gpt-4":{"max_budget":20}}`},
			nil, map[string]interface{}{"gpt-4": map[string]interface{}{"max_budget": float64(20)}},
		},
		{"empty model_max_budget configured", map[string]string{"model_max_budget": "{}"}, nil, map[string]interface{}{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var updatePayload map[string]interface{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/tag/update" {
					if err := json.NewDecoder(r.Body).Decode(&updatePayload); err != nil {
						t.Errorf("failed to decode update payload: %v", err)
					}
				}
				w.Write([]byte(`{"prod":{"name":"prod"}}`))
			}))
			defer srv.Close()

			res := resourceLiteLLMTag()
			prior := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
				"name": "prod", "budget_id": "shared-budget", "model_max_budget": linkedBudgetLimits,
			})
			prior.SetId("prod")
			state := prior.State()
			config := map[string]interface{}{"name": "prod", "description": "Updated description"}
			for key, value := range tc.config {
				config[key] = value
			}
			diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(config), nil)
			if err != nil {
				t.Fatalf("diff failed: %v", err)
			}
			diff.RawConfig = tagRawConfig(tc.config)

			if _, diags := res.Apply(context.Background(), state, diff, NewClient(srv.URL, "test-key", true)); diags.HasError() {
				t.Fatalf("apply failed: %+v", diags)
			}

			if updatePayload["description"] != "Updated description" {
				t.Fatalf("expected the description update to be sent, got %v", updatePayload)
			}
			if got := updatePayload["budget_id"]; got != tc.wantBudgetID {
				t.Errorf("budget_id in update payload = %v, want %v", got, tc.wantBudgetID)
			}
			if got := updatePayload["model_max_budget"]; !reflect.DeepEqual(got, tc.wantModelMaxBudget) {
				t.Errorf("model_max_budget in update payload = %v, want %v", got, tc.wantModelMaxBudget)
			}
		})
	}
}

func TestResourceLiteLLMTagDelete(t *testing.T) {
	var deletePayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/tag/delete" || r.Method != http.MethodPost {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&deletePayload); err != nil {
			t.Errorf("failed to decode delete payload: %v", err)
		}
		w.Write([]byte(`{"message": "deleted"}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{"name": "prod"})
	d.SetId("prod")

	if err := resourceLiteLLMTagDelete(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("delete failed: %v", err)
	}

	if deletePayload["name"] != "prod" {
		t.Errorf("expected delete payload name 'prod', got %v", deletePayload["name"])
	}
	if d.Id() != "" {
		t.Fatalf("expected ID cleared after delete, got %q", d.Id())
	}
}

// count and for_each can only depend on values known at plan time, so a new
// tag must not plan budget_id or model_max_budget as known after apply.
func TestResourceLiteLLMTag_CreatePlanKeepsBudgetAttributesKnown(t *testing.T) {
	for _, config := range []map[string]interface{}{
		{"name": "prod"},
		{"name": "prod", "tpm_limit": 100},
	} {
		diff, err := resourceLiteLLMTag().Diff(context.Background(), nil, terraform.NewResourceConfigRaw(config), nil)
		if err != nil {
			t.Fatalf("diff failed: %v", err)
		}
		for _, key := range []string{"budget_id", "model_max_budget"} {
			if attr := diff.Attributes[key]; attr != nil && attr.NewComputed {
				t.Errorf("config %v: %s is planned as known after apply, so count or for_each on it fails at plan", config, key)
			}
		}
	}
}

func TestResourceLiteLLMTag_LinkedBudgetPlan(t *testing.T) {
	const perModel = `{"gpt-4":{"max_budget":10}}`
	for _, tc := range []struct {
		name      string
		state     map[string]interface{}
		config    map[string]interface{}
		rawConfig map[string]string
		wantDiff  []string
	}{
		{
			"limits the linked budget lacks are not planned",
			map[string]interface{}{"name": "prod", "budget_id": "shared"},
			map[string]interface{}{"name": "prod", "budget_id": "shared", "tpm_limit": 100, "rpm_limit": 5, "max_budget": 5.0, "soft_budget": 4.0, "max_parallel_requests": 2, "budget_duration": "30d", "model_max_budget": perModel},
			map[string]string{"budget_id": "shared", "model_max_budget": perModel},
			nil,
		},
		{
			"a limit the linked budget holds with another value is planned",
			map[string]interface{}{"name": "prod", "budget_id": "shared", "tpm_limit": 50, "model_max_budget": `{"gpt-4":{"max_budget":77}}`},
			map[string]interface{}{"name": "prod", "budget_id": "shared", "tpm_limit": 100, "model_max_budget": perModel},
			map[string]string{"budget_id": "shared", "model_max_budget": perModel},
			[]string{"tpm_limit", "model_max_budget"},
		},
		{
			"a limit added to a budget the proxy created for the tag is planned",
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "tpm_limit": 50},
			map[string]interface{}{"name": "prod", "tpm_limit": 50, "rpm_limit": 5, "model_max_budget": perModel},
			map[string]string{"model_max_budget": perModel},
			[]string{"rpm_limit", "model_max_budget"},
		},
		{
			"a limit added after the tag's own budget_id is written into its config is planned",
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "tpm_limit": 50, "owns_budget": true},
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "tpm_limit": 50, "rpm_limit": 5, "max_budget": 5.0, "model_max_budget": perModel},
			map[string]string{"budget_id": "proxy-created", "model_max_budget": perModel},
			[]string{"rpm_limit", "max_budget", "model_max_budget"},
		},
		{
			"a limit set while moving from the tag's own budget to a shared one is not planned",
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "tpm_limit": 50, "owns_budget": true},
			map[string]interface{}{"name": "prod", "budget_id": "shared", "tpm_limit": 50, "rpm_limit": 5, "model_max_budget": perModel},
			map[string]string{"budget_id": "shared", "model_max_budget": perModel},
			[]string{"budget_id"},
		},
		{
			"the first inline limit on a tag without a budget is planned",
			map[string]interface{}{"name": "prod"},
			map[string]interface{}{"name": "prod", "tpm_limit": 100},
			map[string]string{},
			[]string{"tpm_limit"},
		},
		{
			"the first inline limit with an empty budget_id is planned",
			map[string]interface{}{"name": "prod"},
			map[string]interface{}{"name": "prod", "budget_id": "", "tpm_limit": 100, "model_max_budget": perModel},
			map[string]string{"budget_id": "", "model_max_budget": perModel},
			[]string{"tpm_limit", "model_max_budget"},
		},
		{
			"the literal string null on a tag without a per-model budget",
			map[string]interface{}{"name": "prod"},
			map[string]interface{}{"name": "prod", "model_max_budget": "null"},
			map[string]string{"model_max_budget": "null"},
			nil,
		},
		{
			"the literal string null clears a per-model budget",
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "model_max_budget": perModel},
			map[string]interface{}{"name": "prod", "model_max_budget": "null"},
			map[string]string{"model_max_budget": "null"},
			[]string{"model_max_budget"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res := resourceLiteLLMTag()
			prior := schema.TestResourceDataRaw(t, res.Schema, tc.state)
			prior.SetId("prod")
			state := prior.State()
			state.RawConfig = tagRawConfig(tc.rawConfig)

			diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(tc.config), nil)
			if err != nil {
				t.Fatalf("diff failed: %v", err)
			}
			got := map[string]bool{}
			if diff != nil {
				for key := range diff.Attributes {
					got[key] = true
				}
			}
			want := map[string]bool{}
			for _, key := range tc.wantDiff {
				want[key] = true
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("planned attributes = %v, want %v", got, want)
			}
		})
	}
}

func TestResourceLiteLLMTag_OwnsBudget(t *testing.T) {
	for _, tc := range []struct {
		name       string
		state      map[string]interface{}
		config     map[string]interface{}
		rawConfig  map[string]string
		proxyAfter string
		want       bool
	}{
		{
			"a budget the proxy creates on create is the tag's own",
			nil,
			map[string]interface{}{"name": "prod", "tpm_limit": 100},
			map[string]string{},
			"proxy-created", true,
		},
		{
			"a budget linked on create is shared",
			nil,
			map[string]interface{}{"name": "prod", "budget_id": "shared", "tpm_limit": 100},
			map[string]string{"budget_id": "shared"},
			"shared", false,
		},
		{
			"a budget the proxy creates for a tag's first limit on update is the tag's own",
			map[string]interface{}{"name": "prod"},
			map[string]interface{}{"name": "prod", "tpm_limit": 100},
			map[string]string{},
			"proxy-created", true,
		},
		{
			"the tag's own budget stays its own once budget_id is written into the config",
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "tpm_limit": 50, "owns_budget": true},
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "tpm_limit": 50, "rpm_limit": 5},
			map[string]string{"budget_id": "proxy-created"},
			"proxy-created", true,
		},
		{
			"moving from the tag's own budget to another one makes it shared",
			map[string]interface{}{"name": "prod", "budget_id": "proxy-created", "tpm_limit": 50, "owns_budget": true},
			map[string]interface{}{"name": "prod", "budget_id": "shared", "tpm_limit": 50},
			map[string]string{"budget_id": "shared"},
			"shared", false,
		},
		{
			"a linked budget stays shared after budget_id is removed from the config",
			map[string]interface{}{"name": "prod", "budget_id": "shared", "tpm_limit": 50},
			map[string]interface{}{"name": "prod", "tpm_limit": 60},
			map[string]string{},
			"shared", false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				fmt.Fprintf(w, `{"prod":{"name":"prod","litellm_budget_table":{"budget_id":%q,"tpm_limit":100}}}`, tc.proxyAfter)
			}))
			defer srv.Close()

			res := resourceLiteLLMTag()
			var state *terraform.InstanceState
			if tc.state != nil {
				prior := schema.TestResourceDataRaw(t, res.Schema, tc.state)
				prior.SetId("prod")
				state = prior.State()
				state.RawConfig = tagRawConfig(tc.rawConfig)
			}
			diff, err := res.Diff(context.Background(), state, terraform.NewResourceConfigRaw(tc.config), nil)
			if err != nil {
				t.Fatalf("diff failed: %v", err)
			}
			diff.RawConfig = tagRawConfig(tc.rawConfig)

			applied, diags := res.Apply(context.Background(), state, diff, NewClient(srv.URL, "test-key", true))
			if diags.HasError() {
				t.Fatalf("apply failed: %+v", diags)
			}
			if got := applied.Attributes["owns_budget"] == "true"; got != tc.want {
				t.Errorf("owns_budget = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestResourceLiteLLMTagRead_BudgetReplacedOutsideTerraformIsNotOwned(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Write([]byte(`{"prod":{"name":"prod","litellm_budget_table":{"budget_id":"other","tpm_limit":100}}}`))
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMTag().Schema, map[string]interface{}{
		"name": "prod", "budget_id": "proxy-created", "tpm_limit": 100, "owns_budget": true,
	})
	d.SetId("prod")
	if err := resourceLiteLLMTagRead(d, NewClient(srv.URL, "test-key", true)); err != nil {
		t.Fatalf("read failed: %v", err)
	}
	if d.Get("owns_budget").(bool) {
		t.Error("a budget attached outside Terraform must not be treated as the tag's own")
	}
}
