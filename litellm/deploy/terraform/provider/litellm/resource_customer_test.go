package litellm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func TestProviderCustomerRegistration(t *testing.T) {
	p := Provider()
	if err := p.InternalValidate(); err != nil {
		t.Fatalf("provider internal validation failed: %v", err)
	}
	if _, ok := p.ResourcesMap["litellm_customer"]; !ok {
		t.Fatal("expected litellm_customer resource to be registered")
	}
	if _, ok := p.DataSourcesMap["litellm_customer"]; !ok {
		t.Fatal("expected litellm_customer data source to be registered")
	}
	if _, ok := p.DataSourcesMap["litellm_customers"]; !ok {
		t.Fatal("expected litellm_customers data source to be registered")
	}
}

func TestResourceLiteLLMCustomerCRUD(t *testing.T) {
	var createPayload map[string]interface{}
	var updatePayloads []map[string]interface{}
	var deletePayload map[string]interface{}
	var lastInfoQuery string

	state := map[string]interface{}{
		"user_id":              "customer+1@example.com",
		"alias":                "Team Alpha",
		"blocked":              true,
		"spend":                12.5,
		"allowed_model_region": "us",
		"default_model":        "gpt-4o",
		"models":               []string{"gpt-4o", "claude-3-5-sonnet"},
		"budget_id":            "budget-generated-1",
		"object_permission_id": "op-123",
		"object_permission": map[string]interface{}{
			"object_permission_id": "op-123",
			"mcp_servers":          []string{"mcp-1"},
			"vector_stores":        []string{},
		},
		"litellm_budget_table": map[string]interface{}{
			"budget_id":             "budget-generated-1",
			"max_budget":            100.0,
			"soft_budget":           80.0,
			"max_parallel_requests": 5,
			"tpm_limit":             50000,
			"rpm_limit":             100,
			"tpd_limit":             500000,
			"budget_duration":       "30d",
			"model_max_budget":      map[string]interface{}{"gpt-4o": map[string]interface{}{"max_budget": 50.0}},
			"model_tpm_limit":       map[string]interface{}{"gpt-4o": 25000},
			"model_rpm_limit":       map[string]interface{}{"gpt-4o": 50},
			"budget_reset_at":       "2026-06-01T00:00:00Z",
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/customer/new":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Fatalf("failed to decode create payload: %v", err)
			}
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(state)
		case r.Method == http.MethodGet && r.URL.Path == "/customer/info":
			lastInfoQuery = r.URL.RawQuery
			if r.URL.Query().Get("end_user_id") != "customer+1@example.com" {
				http.Error(w, "not found", http.StatusNotFound)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(state)
		case r.Method == http.MethodPost && r.URL.Path == "/customer/update":
			var body map[string]interface{}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("failed to decode update payload: %v", err)
			}
			updatePayloads = append(updatePayloads, body)
			if v, ok := body["alias"]; ok {
				state["alias"] = v
			}
			if v, ok := body["blocked"]; ok {
				state["blocked"] = v
			}
			if v, ok := body["models"]; ok {
				state["models"] = v
			}
			if v, ok := body["max_budget"]; ok {
				state["litellm_budget_table"].(map[string]interface{})["max_budget"] = v
			}
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(state)
		case r.Method == http.MethodPost && r.URL.Path == "/customer/delete":
			if err := json.NewDecoder(r.Body).Decode(&deletePayload); err != nil {
				t.Fatalf("failed to decode delete payload: %v", err)
			}
			w.Header().Set("Content-Type", "application/json")
			w.Write([]byte(`{"message":"deleted","deleted_customers":["customer+1@example.com"]}`))
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			http.Error(w, "unexpected", http.StatusInternalServerError)
		}
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()

	rawCreate := map[string]interface{}{
		"user_id":               "customer+1@example.com",
		"alias":                 "Team Alpha",
		"blocked":               true,
		"allowed_model_region":  "us",
		"default_model":         "gpt-4o",
		"models":                []interface{}{"gpt-4o", "claude-3-5-sonnet"},
		"max_budget":            100.0,
		"soft_budget":           80.0,
		"max_parallel_requests": 5,
		"tpm_limit":             50000,
		"rpm_limit":             100,
		"tpd_limit":             500000,
		"budget_duration":       "30d",
		"model_max_budget":      `{"gpt-4o":{"max_budget":50.0}}`,
		"model_tpm_limit":       `{"gpt-4o":25000}`,
		"model_rpm_limit":       `{"gpt-4o":50}`,
		"object_permission":     `{"mcp_servers":["mcp-1"]}`,
	}
	d := schema.TestResourceDataRaw(t, res.Schema, rawCreate)

	if err := resourceLiteLLMCustomerCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	if d.Id() != "customer+1@example.com" {
		t.Fatalf("expected id 'customer+1@example.com', got %q", d.Id())
	}
	if !strings.Contains(lastInfoQuery, "end_user_id=customer%2B1%40example.com") {
		t.Fatalf("expected URL-escaped end_user_id query, got %q", lastInfoQuery)
	}
	if createPayload["user_id"] != "customer+1@example.com" {
		t.Fatalf("expected user_id in create payload, got %v", createPayload["user_id"])
	}
	if createPayload["blocked"] != true {
		t.Fatalf("expected blocked=true in create payload, got %v", createPayload["blocked"])
	}
	if createPayload["max_budget"] != 100.0 {
		t.Fatalf("expected max_budget=100 in create payload, got %v", createPayload["max_budget"])
	}
	if _, ok := createPayload["object_permission"].(map[string]interface{}); !ok {
		t.Fatalf("expected parsed JSON object for object_permission, got %T", createPayload["object_permission"])
	}
	if d.Get("effective_budget_id").(string) != "budget-generated-1" {
		t.Fatalf("expected computed effective_budget_id 'budget-generated-1', got %q", d.Get("effective_budget_id").(string))
	}
	if d.Get("budget_id").(string) != "" {
		t.Fatalf("expected budget_id to remain empty for inline budget, got %q", d.Get("budget_id").(string))
	}
	if d.Get("spend").(float64) != 12.5 {
		t.Fatalf("expected spend 12.5, got %v", d.Get("spend"))
	}
	if d.Get("object_permission_id").(string) != "op-123" {
		t.Fatalf("expected object_permission_id 'op-123', got %q", d.Get("object_permission_id").(string))
	}
	if d.Get("object_permission").(string) != `{"mcp_servers":["mcp-1"]}` {
		t.Fatalf("expected configured object_permission preserved without server defaults, got %q", d.Get("object_permission").(string))
	}
	if d.Get("budget_reset_at").(string) != "2026-06-01T00:00:00Z" {
		t.Fatalf("expected budget_reset_at '2026-06-01T00:00:00Z', got %q", d.Get("budget_reset_at").(string))
	}

	d.Set("blocked", false)
	d.Set("alias", "Team Alpha Updated")
	d.Set("models", []interface{}{})
	d.Set("max_budget", 250.0)

	if err := resourceLiteLLMCustomerUpdate(d, client); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if len(updatePayloads) != 1 {
		t.Fatalf("expected 1 update call, got %d", len(updatePayloads))
	}
	upd := updatePayloads[0]
	if upd["user_id"] != "customer+1@example.com" {
		t.Fatalf("expected user_id in update payload, got %v", upd["user_id"])
	}
	blockedVal, hasBlocked := upd["blocked"]
	if !hasBlocked || blockedVal != false {
		t.Fatalf("expected explicit blocked=false in update payload, got has=%v val=%v", hasBlocked, blockedVal)
	}
	if upd["alias"] != "Team Alpha Updated" {
		t.Fatalf("expected updated alias in payload, got %v", upd["alias"])
	}
	for _, createOnly := range []string{"soft_budget", "tpm_limit", "rpm_limit", "tpd_limit", "budget_duration", "model_max_budget"} {
		if _, exists := upd[createOnly]; exists {
			t.Fatalf("update payload must not include create-only field %q", createOnly)
		}
	}

	if err := resourceLiteLLMCustomerDelete(d, client); err != nil {
		t.Fatalf("delete failed: %v", err)
	}
	if d.Id() != "" {
		t.Fatalf("expected empty id after delete, got %q", d.Id())
	}
	userIDs, ok := deletePayload["user_ids"].([]interface{})
	if !ok || len(userIDs) != 1 || userIDs[0] != "customer+1@example.com" {
		t.Fatalf("unexpected delete payload: %+v", deletePayload)
	}
}

func TestResourceLiteLLMCustomerExternalBudgetIDNoDrift(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := map[string]interface{}{
			"user_id":   "cust-ext-budget",
			"alias":     "External Budget Customer",
			"blocked":   false,
			"spend":     0.0,
			"budget_id": "shared-tier-pro",
			"litellm_budget_table": map[string]interface{}{
				"budget_id":             "shared-tier-pro",
				"max_budget":            500.0,
				"soft_budget":           400.0,
				"max_parallel_requests": 10,
				"tpm_limit":             100000,
				"rpm_limit":             500,
				"tpd_limit":             1000000,
				"budget_duration":       "30d",
				"budget_reset_at":       "2026-07-01T00:00:00Z",
			},
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"user_id":   "cust-ext-budget",
		"alias":     "External Budget Customer",
		"budget_id": "shared-tier-pro",
	})

	if err := resourceLiteLLMCustomerCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}

	if d.Get("budget_id").(string) != "shared-tier-pro" {
		t.Fatalf("expected budget_id 'shared-tier-pro', got %q", d.Get("budget_id").(string))
	}
	if d.Get("budget_reset_at").(string) != "2026-07-01T00:00:00Z" {
		t.Fatalf("expected computed budget_reset_at populated, got %q", d.Get("budget_reset_at").(string))
	}
	if v := d.Get("max_budget").(float64); v != 0 {
		t.Fatalf("expected max_budget unset (0) when using external budget_id, got %v", v)
	}
	if v := d.Get("tpm_limit").(int); v != 0 {
		t.Fatalf("expected tpm_limit unset (0) when using external budget_id, got %v", v)
	}
	if v := d.Get("budget_duration").(string); v != "" {
		t.Fatalf("expected budget_duration unset when using external budget_id, got %q", v)
	}
}

func TestResourceLiteLLMCustomerReadAndDeleteNotFound(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"End User Id=missing does not exist in db"}}`, http.StatusNotFound)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()

	dRead := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{"user_id": "missing"})
	dRead.SetId("missing")
	if err := resourceLiteLLMCustomerRead(dRead, client); err != nil {
		t.Fatalf("expected nil error on 404 read, got: %v", err)
	}
	if dRead.Id() != "" {
		t.Fatalf("expected state ID cleared on 404 read, got %q", dRead.Id())
	}

	dDel := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{"user_id": "missing"})
	dDel.SetId("missing")
	if err := resourceLiteLLMCustomerDelete(dDel, client); err != nil {
		t.Fatalf("expected idempotent nil error on 404 delete, got: %v", err)
	}
	if dDel.Id() != "" {
		t.Fatalf("expected state ID cleared on 404 delete, got %q", dDel.Id())
	}
}

func TestResourceLiteLLMCustomerImportRead(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resp := map[string]interface{}{
			"user_id":              "cust-import",
			"alias":                "Imported Customer",
			"blocked":              false,
			"spend":                4.25,
			"allowed_model_region": "eu",
			"default_model":        "gpt-4o-mini",
			"models":               []string{"gpt-4o-mini"},
			"budget_id":            "budget-imp",
			"object_permission_id": "op-imp",
			"object_permission": map[string]interface{}{
				"object_permission_id": "op-imp",
				"mcp_servers":          []string{"mcp-eu"},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{})
	d.SetId("cust-import")

	if err := resourceLiteLLMCustomerRead(d, client); err != nil {
		t.Fatalf("import read failed: %v", err)
	}
	if d.Get("user_id").(string) != "cust-import" {
		t.Fatalf("expected user_id 'cust-import', got %q", d.Get("user_id").(string))
	}
	if d.Get("effective_budget_id").(string) != "budget-imp" {
		t.Fatalf("expected effective_budget_id 'budget-imp', got %q", d.Get("effective_budget_id").(string))
	}

	importedData := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{})
	importedData.SetId("cust-import")
	importedList, err := res.Importer.StateContext(context.Background(), importedData, client)
	if err != nil {
		t.Fatalf("importer StateContext failed: %v", err)
	}
	if len(importedList) != 1 || importedList[0].Get("budget_id").(string) != "budget-imp" {
		t.Fatalf("expected importer to preserve attached budget_id 'budget-imp', got %+v", importedList)
	}
	if d.Get("allowed_model_region").(string) != "eu" {
		t.Fatalf("expected allowed_model_region 'eu', got %q", d.Get("allowed_model_region").(string))
	}
	if d.Get("object_permission_id").(string) != "op-imp" {
		t.Fatalf("expected object_permission_id 'op-imp', got %q", d.Get("object_permission_id").(string))
	}
	permStr := d.Get("object_permission").(string)
	if strings.Contains(permStr, "object_permission_id") {
		t.Fatalf("expected object_permission_id stripped from imported object_permission JSON, got %q", permStr)
	}
	if !strings.Contains(permStr, "mcp-eu") {
		t.Fatalf("expected mcp_servers preserved in imported object_permission JSON, got %q", permStr)
	}
}

func TestResourceLiteLLMCustomerInvalidJSONRejected(t *testing.T) {
	res := resourceLiteLLMCustomer()
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"user_id":           "cust-bad-json",
		"object_permission": `["not-an-object"]`,
	})
	if _, err := buildCustomerCreateData(d); err == nil {
		t.Fatal("expected error for non-object object_permission JSON")
	}
}

func TestDataSourceLiteLLMCustomer(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/customer/info" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		if r.URL.Query().Get("end_user_id") == "not-found" {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		resp := map[string]interface{}{
			"user_id":              "cust-ds-1",
			"alias":                "Data Source Customer",
			"blocked":              true,
			"spend":                3.5,
			"allowed_model_region": "us",
			"default_model":        "gpt-4o",
			"models":               []string{"gpt-4o"},
			"budget_id":            "budget-ds-1",
			"litellm_budget_table": map[string]interface{}{
				"budget_id":             "budget-ds-1",
				"max_budget":            50.0,
				"soft_budget":           40.0,
				"max_parallel_requests": 3,
				"tpm_limit":             20000,
				"rpm_limit":             60,
				"tpd_limit":             200000,
				"budget_duration":       "7d",
				"budget_reset_at":       "2026-06-15T00:00:00Z",
			},
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	ds := dataSourceLiteLLMCustomer()

	d := schema.TestResourceDataRaw(t, ds.Schema, map[string]interface{}{"user_id": "cust-ds-1"})
	if err := dataSourceLiteLLMCustomerRead(d, client); err != nil {
		t.Fatalf("customer data source read failed: %v", err)
	}
	if d.Id() != "cust-ds-1" {
		t.Fatalf("expected id 'cust-ds-1', got %q", d.Id())
	}
	if d.Get("alias").(string) != "Data Source Customer" {
		t.Fatalf("expected alias 'Data Source Customer', got %q", d.Get("alias").(string))
	}
	if d.Get("blocked").(bool) != true {
		t.Fatal("expected blocked=true")
	}
	if d.Get("max_budget").(float64) != 50.0 {
		t.Fatalf("expected max_budget=50.0, got %v", d.Get("max_budget"))
	}
	if d.Get("tpd_limit").(int) != 200000 {
		t.Fatalf("expected tpd_limit=200000, got %v", d.Get("tpd_limit"))
	}

	dMissing := schema.TestResourceDataRaw(t, ds.Schema, map[string]interface{}{"user_id": "not-found"})
	if err := dataSourceLiteLLMCustomerRead(dMissing, client); err == nil {
		t.Fatal("expected error when customer data source returns 404")
	}
}

func TestDataSourceLiteLLMCustomers(t *testing.T) {
	var seenQuery string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/customer/list" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.String())
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		seenQuery = r.URL.RawQuery
		resp := []map[string]interface{}{
			{
				"user_id": "customer-1",
				"alias":   "Customer One",
				"blocked": false,
				"spend":   1.0,
			},
			{
				"user_id": "customer-2",
				"alias":   "Customer Two",
				"blocked": true,
				"spend":   2.5,
			},
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	ds := dataSourceLiteLLMCustomers()

	d := schema.TestResourceDataRaw(t, ds.Schema, map[string]interface{}{
		"page":      2,
		"page_size": 25,
		"search":    "customer",
	})
	if err := dataSourceLiteLLMCustomersRead(d, client); err != nil {
		t.Fatalf("customers data source read failed: %v", err)
	}
	if seenQuery != "page=2&page_size=25&search=customer" {
		t.Fatalf("unexpected list query: %q", seenQuery)
	}
	ids := d.Get("ids").([]interface{})
	if len(ids) != 2 || ids[0] != "customer-1" || ids[1] != "customer-2" {
		t.Fatalf("unexpected ids: %+v", ids)
	}
	customers := d.Get("customers").([]interface{})
	if len(customers) != 2 {
		t.Fatalf("expected 2 customers, got %d", len(customers))
	}
	first := customers[0].(map[string]interface{})
	if first["alias"] != "Customer One" || first["blocked"] != false {
		t.Fatalf("unexpected first customer: %+v", first)
	}
}

func TestResourceLiteLLMCustomerUpdateDiffAndZeroDrift(t *testing.T) {
	var updatePayloads []map[string]interface{}
	current := map[string]interface{}{
		"user_id":              "cust-diff-1",
		"alias":                "Initial Alias",
		"blocked":              true,
		"spend":                0.0,
		"allowed_model_region": "us",
		"default_model":        "gpt-4o",
		"models":               []interface{}{"gpt-4o", "claude-3-5-sonnet"},
		"budget_id":            "budget-diff-1",
		"object_permission_id": "op-diff-1",
		"object_permission": map[string]interface{}{
			"object_permission_id": "op-diff-1",
			"mcp_servers":          []interface{}{"mcp-a"},
		},
		"litellm_budget_table": map[string]interface{}{
			"budget_id":  "budget-diff-1",
			"max_budget": 100.0,
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/customer/new":
			json.NewEncoder(w).Encode(current)
		case r.Method == http.MethodGet && r.URL.Path == "/customer/info":
			json.NewEncoder(w).Encode(current)
		case r.Method == http.MethodPost && r.URL.Path == "/customer/update":
			var body map[string]interface{}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("failed to decode update: %v", err)
			}
			updatePayloads = append(updatePayloads, body)
			if v, ok := body["alias"]; ok {
				current["alias"] = v
			}
			if v, ok := body["blocked"]; ok {
				current["blocked"] = v
			}
			if v, ok := body["models"]; ok {
				current["models"] = v
			}
			if v, ok := body["max_budget"]; ok {
				current["litellm_budget_table"].(map[string]interface{})["max_budget"] = v
			}
			if v, ok := body["object_permission"]; ok {
				current["object_permission"] = v
			}
			json.NewEncoder(w).Encode(current)
		default:
			http.Error(w, "unexpected", http.StatusInternalServerError)
		}
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()

	initialCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":              "cust-diff-1",
		"alias":                "Initial Alias",
		"blocked":              true,
		"allowed_model_region": "us",
		"default_model":        "gpt-4o",
		"models":               []interface{}{"gpt-4o", "claude-3-5-sonnet"},
		"max_budget":           100.0,
		"object_permission":    `{"mcp_servers":["mcp-a"]}`,
	})

	ctx := context.Background()
	createDiff, err := res.Diff(ctx, nil, initialCfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	noOpDiff, err := res.Diff(ctx, state, initialCfg, client)
	if err != nil {
		t.Fatalf("no-op diff failed: %v", err)
	}
	if !noOpDiff.Empty() {
		t.Fatalf("expected empty diff after create, got: %+v", noOpDiff.Attributes)
	}

	updatedCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":              "cust-diff-1",
		"alias":                "Updated Alias",
		"blocked":              false,
		"allowed_model_region": "us",
		"default_model":        "gpt-4o",
		"models":               []interface{}{},
		"max_budget":           250.0,
		"object_permission":    `{"mcp_servers":["mcp-b"]}`,
	})

	updateDiff, err := res.Diff(ctx, state, updatedCfg, client)
	if err != nil {
		t.Fatalf("update diff failed: %v", err)
	}
	if updateDiff.RequiresNew() {
		t.Fatalf("expected in-place update without ForceNew, got diff: %+v", updateDiff.Attributes)
	}
	state, diags = res.Apply(ctx, state, updateDiff, client)
	if diags.HasError() {
		t.Fatalf("update apply failed: %v", diags)
	}

	if len(updatePayloads) != 1 {
		t.Fatalf("expected 1 update call, got %d", len(updatePayloads))
	}
	upd := updatePayloads[0]
	if upd["blocked"] != false {
		t.Fatalf("expected blocked=false in update payload, got %v", upd["blocked"])
	}
	if upd["max_budget"] != 250.0 {
		t.Fatalf("expected max_budget=250 in update payload, got %v", upd["max_budget"])
	}
	modelsVal, hasModels := upd["models"]
	if !hasModels {
		t.Fatal("expected models key present in update payload when cleared to []")
	}
	if slice, ok := modelsVal.([]interface{}); !ok || len(slice) != 0 {
		t.Fatalf("expected empty models slice in update payload, got %#v", modelsVal)
	}
	opVal, hasOP := upd["object_permission"].(map[string]interface{})
	if !hasOP {
		t.Fatalf("expected object_permission object in update payload, got %#v", upd["object_permission"])
	}
	if servers, ok := opVal["mcp_servers"].([]interface{}); !ok || len(servers) != 1 || servers[0] != "mcp-b" {
		t.Fatalf("unexpected updated object_permission: %#v", opVal)
	}

	postUpdateDiff, err := res.Diff(ctx, state, updatedCfg, client)
	if err != nil {
		t.Fatalf("post-update diff failed: %v", err)
	}
	if !postUpdateDiff.Empty() {
		t.Fatalf("expected empty diff after update, got: %+v", postUpdateDiff.Attributes)
	}
}

func TestResourceLiteLLMCustomerObjectPermissionDriftDetected(t *testing.T) {
	current := map[string]interface{}{
		"user_id":              "cust-perm-drift",
		"blocked":              false,
		"spend":                0.0,
		"object_permission_id": "op-1",
		"object_permission": map[string]interface{}{
			"object_permission_id": "op-1",
			"mcp_servers":          []interface{}{"mcp-1"},
			"vector_stores":        []interface{}{},
			"agents":               nil,
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(current)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	cfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":           "cust-perm-drift",
		"object_permission": `{"mcp_servers":["mcp-1"]}`,
	})

	ctx := context.Background()
	createDiff, err := res.Diff(ctx, nil, cfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	cleanDiff, err := res.Diff(ctx, state, cfg, client)
	if err != nil {
		t.Fatalf("clean diff failed: %v", err)
	}
	if !cleanDiff.Empty() {
		t.Fatalf("expected zero drift when server only adds default empty/null fields, got: %+v", cleanDiff.Attributes)
	}

	current["object_permission"] = map[string]interface{}{
		"object_permission_id": "op-1",
		"mcp_servers":          []interface{}{"mcp-1", "mcp-extra"},
		"vector_stores":        []interface{}{"vs-extra"},
	}
	refreshed, diags := res.RefreshWithoutUpgrade(ctx, state, client)
	if diags.HasError() {
		t.Fatalf("refresh failed: %v", diags)
	}
	driftDiff, err := res.Diff(ctx, refreshed, cfg, client)
	if err != nil {
		t.Fatalf("drift diff failed: %v", err)
	}
	if driftDiff.Empty() {
		t.Fatal("expected plan diff when out-of-band extra permissions are added on the server")
	}
	if _, ok := driftDiff.Attributes["object_permission"]; !ok {
		t.Fatalf("expected object_permission in drift diff, got: %+v", driftDiff.Attributes)
	}
}

func TestResourceLiteLLMCustomerEmptyObjectPermissionZeroDrift(t *testing.T) {
	current := map[string]interface{}{
		"user_id":           "cust-empty-perm",
		"blocked":           false,
		"spend":             0.0,
		"object_permission": nil,
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(current)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	emptyPermCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":           "cust-empty-perm",
		"object_permission": `{}`,
	})

	ctx := context.Background()
	createDiff, err := res.Diff(ctx, nil, emptyPermCfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	noOpDiff, err := res.Diff(ctx, state, emptyPermCfg, client)
	if err != nil {
		t.Fatalf("no-op diff failed: %v", err)
	}
	if !noOpDiff.Empty() {
		t.Fatalf("expected empty diff when object_permission is explicitly '{}', got: %+v", noOpDiff.Attributes)
	}
}

func TestResourceLiteLLMCustomerEmptyModelMapZeroDrift(t *testing.T) {
	current := map[string]interface{}{
		"user_id":   "cust-empty-maps",
		"blocked":   false,
		"spend":     0.0,
		"budget_id": "budget-empty-maps",
		"litellm_budget_table": map[string]interface{}{
			"budget_id":        "budget-empty-maps",
			"model_max_budget": map[string]interface{}{},
			"model_tpm_limit":  map[string]interface{}{},
			"model_rpm_limit":  nil,
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(current)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	cfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":          "cust-empty-maps",
		"model_max_budget": `{}`,
		"model_tpm_limit":  `{}`,
		"model_rpm_limit":  `{}`,
	})

	ctx := context.Background()
	createDiff, err := res.Diff(ctx, nil, cfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	noOpDiff, err := res.Diff(ctx, state, cfg, client)
	if err != nil {
		t.Fatalf("no-op diff failed: %v", err)
	}
	if !noOpDiff.Empty() {
		t.Fatalf("expected empty diff when inline model maps are explicitly '{}', got: %+v", noOpDiff.Attributes)
	}
}

func TestResourceLiteLLMCustomerZeroMaxBudgetAndClearedLimits(t *testing.T) {
	var createPayload map[string]interface{}
	current := map[string]interface{}{
		"user_id":   "cust-zero-cap",
		"blocked":   false,
		"spend":     0.0,
		"budget_id": "budget-zero-1",
		"litellm_budget_table": map[string]interface{}{
			"budget_id":  "budget-zero-1",
			"max_budget": 0.0,
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodPost && r.URL.Path == "/customer/new" {
			json.NewDecoder(r.Body).Decode(&createPayload)
		}
		json.NewEncoder(w).Encode(current)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	zeroCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":    "cust-zero-cap",
		"max_budget": 0.0,
	})

	ctx := context.Background()
	createDiff, err := res.Diff(ctx, nil, zeroCfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	val, hasMaxBudget := createPayload["max_budget"]
	if !hasMaxBudget || val != 0.0 {
		t.Fatalf("expected explicit max_budget=0 sent on create, got has=%v val=%v", hasMaxBudget, val)
	}

	current["litellm_budget_table"] = map[string]interface{}{
		"budget_id":  "budget-zero-1",
		"max_budget": 100.0,
	}
	positiveCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":    "cust-zero-cap",
		"max_budget": 100.0,
	})
	posDiff, err := res.Diff(ctx, state, positiveCfg, client)
	if err != nil {
		t.Fatalf("positive diff failed: %v", err)
	}
	if posDiff.RequiresNew() {
		t.Fatalf("expected raising max_budget from 0 to 100 to update in place, got: %+v", posDiff.Attributes)
	}
	state, diags = res.Apply(ctx, state, posDiff, client)
	if diags.HasError() {
		t.Fatalf("positive apply failed: %v", diags)
	}

	toZeroDiff, err := res.Diff(ctx, state, zeroCfg, client)
	if err != nil {
		t.Fatalf("to-zero diff failed: %v", err)
	}
	if !toZeroDiff.RequiresNew() {
		t.Fatalf("expected lowering max_budget to 0 to require replacement, got: %+v", toZeroDiff.Attributes)
	}

	current["litellm_budget_table"] = nil
	refreshed, diags := res.RefreshWithoutUpgrade(ctx, state, client)
	if diags.HasError() {
		t.Fatalf("refresh with nil budget failed: %v", diags)
	}
	missingBudgetDiff, err := res.Diff(ctx, refreshed, positiveCfg, client)
	if err != nil {
		t.Fatalf("missing budget diff failed: %v", err)
	}
	if missingBudgetDiff.Empty() {
		t.Fatal("expected plan diff when server clears customer budget out-of-band")
	}
	if _, ok := missingBudgetDiff.Attributes["max_budget"]; !ok {
		t.Fatalf("expected max_budget in drift diff, got: %+v", missingBudgetDiff.Attributes)
	}
}

func TestResourceLiteLLMCustomerRemovedSettingsBehavior(t *testing.T) {
	var updatePayloads []map[string]interface{}
	current := map[string]interface{}{
		"user_id":              "cust-remove-1",
		"blocked":              false,
		"spend":                0.0,
		"allowed_model_region": "us",
		"default_model":        "gpt-4o",
		"object_permission_id": "op-rm-1",
		"object_permission": map[string]interface{}{
			"object_permission_id": "op-rm-1",
			"mcp_servers":          []interface{}{"mcp-1"},
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodPost && r.URL.Path == "/customer/update" {
			var body map[string]interface{}
			json.NewDecoder(r.Body).Decode(&body)
			updatePayloads = append(updatePayloads, body)
			if v, ok := body["default_model"]; ok {
				current["default_model"] = v
			}
		}
		json.NewEncoder(w).Encode(current)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	fullCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":              "cust-remove-1",
		"allowed_model_region": "us",
		"default_model":        "gpt-4o",
		"object_permission":    `{"mcp_servers":["mcp-1"]}`,
	})

	ctx := context.Background()
	createDiff, err := res.Diff(ctx, nil, fullCfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	removeDefaultModelCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":              "cust-remove-1",
		"allowed_model_region": "us",
		"object_permission":    `{"mcp_servers":["mcp-1"]}`,
	})
	clearDefaultDiff, err := res.Diff(ctx, state, removeDefaultModelCfg, client)
	if err != nil {
		t.Fatalf("remove default_model diff failed: %v", err)
	}
	if clearDefaultDiff.RequiresNew() {
		t.Fatalf("expected removing default_model to update in place, got: %+v", clearDefaultDiff.Attributes)
	}
	state, diags = res.Apply(ctx, state, clearDefaultDiff, client)
	if diags.HasError() {
		t.Fatalf("remove default_model apply failed: %v", diags)
	}
	if len(updatePayloads) != 1 || updatePayloads[0]["default_model"] != "" {
		t.Fatalf("expected empty default_model sent to clear it, got: %+v", updatePayloads)
	}

	removeRegionCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":           "cust-remove-1",
		"object_permission": `{"mcp_servers":["mcp-1"]}`,
	})
	removeRegionDiff, err := res.Diff(ctx, state, removeRegionCfg, client)
	if err != nil {
		t.Fatalf("remove allowed_model_region diff failed: %v", err)
	}
	if !removeRegionDiff.RequiresNew() {
		t.Fatalf("expected removing allowed_model_region to require replacement, got: %+v", removeRegionDiff.Attributes)
	}

	removePermCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":              "cust-remove-1",
		"allowed_model_region": "us",
	})
	removePermDiff, err := res.Diff(ctx, state, removePermCfg, client)
	if err != nil {
		t.Fatalf("remove object_permission diff failed: %v", err)
	}
	if !removePermDiff.RequiresNew() {
		t.Fatalf("expected removing object_permission to require replacement, got: %+v", removePermDiff.Attributes)
	}
}

func TestResourceLiteLLMCustomerRemovedBudgetIDForcesReplacement(t *testing.T) {
	current := map[string]interface{}{
		"user_id":   "cust-shared-budget",
		"blocked":   false,
		"spend":     0.0,
		"budget_id": "shared-budget-1",
		"litellm_budget_table": map[string]interface{}{
			"budget_id":  "shared-budget-1",
			"max_budget": 500.0,
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(current)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	initialCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":   "cust-shared-budget",
		"budget_id": "shared-budget-1",
	})

	ctx := context.Background()
	createDiff, err := res.Diff(ctx, nil, initialCfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	removedBudgetCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id": "cust-shared-budget",
	})
	removedDiff, err := res.Diff(ctx, state, removedBudgetCfg, client)
	if err != nil {
		t.Fatalf("diff removing budget_id failed: %v", err)
	}
	if !removedDiff.RequiresNew() {
		t.Fatalf("expected ForceNew when removing budget_id, got diff: %+v", removedDiff.Attributes)
	}

	switchToInlineCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":    "cust-shared-budget",
		"max_budget": 50.0,
	})
	switchDiff, err := res.Diff(ctx, state, switchToInlineCfg, client)
	if err != nil {
		t.Fatalf("diff switching budget_id to max_budget failed: %v", err)
	}
	if !switchDiff.RequiresNew() {
		t.Fatalf("expected ForceNew when switching from budget_id to inline max_budget, got diff: %+v", switchDiff.Attributes)
	}
}

func TestResourceLiteLLMCustomerObjectPermissionKeyRemovalAndEmptyRemoval(t *testing.T) {
	current := map[string]interface{}{
		"user_id":              "cust-perm-keys",
		"blocked":              false,
		"spend":                0.0,
		"object_permission_id": "op-keys-1",
		"object_permission": map[string]interface{}{
			"object_permission_id": "op-keys-1",
			"mcp_servers":          []string{"mcp-1"},
			"agents":               []string{"agent-1"},
		},
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(current)
	}))
	defer server.Close()

	client := NewClient(server.URL, "test-api-key", false)
	res := resourceLiteLLMCustomer()
	ctx := context.Background()

	initialCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":           "cust-perm-keys",
		"object_permission": `{"mcp_servers":["mcp-1"],"agents":["agent-1"]}`,
	})
	createDiff, err := res.Diff(ctx, nil, initialCfg, client)
	if err != nil {
		t.Fatalf("create diff failed: %v", err)
	}
	state, diags := res.Apply(ctx, nil, createDiff, client)
	if diags.HasError() {
		t.Fatalf("create apply failed: %v", diags)
	}

	dropKeyCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":           "cust-perm-keys",
		"object_permission": `{"mcp_servers":["mcp-1"]}`,
	})
	dropKeyDiff, err := res.Diff(ctx, state, dropKeyCfg, client)
	if err != nil {
		t.Fatalf("drop key diff failed: %v", err)
	}
	if !dropKeyDiff.RequiresNew() {
		t.Fatalf("expected ForceNew when removing a key from object_permission, got: %+v", dropKeyDiff.Attributes)
	}

	current["object_permission"] = nil
	current["object_permission_id"] = nil
	emptyObjCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id":           "cust-perm-keys",
		"object_permission": `{}`,
	})
	emptyCreateDiff, err := res.Diff(ctx, nil, emptyObjCfg, client)
	if err != nil {
		t.Fatalf("empty object create diff failed: %v", err)
	}
	emptyState, diags := res.Apply(ctx, nil, emptyCreateDiff, client)
	if diags.HasError() {
		t.Fatalf("empty object create apply failed: %v", diags)
	}

	unsetPermCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"user_id": "cust-perm-keys",
	})
	unsetDiff, err := res.Diff(ctx, emptyState, unsetPermCfg, client)
	if err != nil {
		t.Fatalf("unset empty object_permission diff failed: %v", err)
	}
	updatedState, diags := res.Apply(ctx, emptyState, unsetDiff, client)
	if diags.HasError() {
		t.Fatalf("removing explicit '{}' object_permission should succeed without error, got: %v", diags)
	}
	postDiff, err := res.Diff(ctx, updatedState, unsetPermCfg, client)
	if err != nil {
		t.Fatalf("post-unset diff failed: %v", err)
	}
	if !postDiff.Empty() {
		t.Fatalf("expected zero drift after removing explicit '{}' object_permission, got: %+v", postDiff.Attributes)
	}
}
