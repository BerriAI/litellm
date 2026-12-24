package litellm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/resource"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func TestOrganizationReadsAssignedBudget(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/organization/info" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		w.Write([]byte(`[{"organization_id":"example","budget_id":"example-budget","litellm_budget_table":{"model_max_budget":{"example-model":{"max_budget":50}}}}]`))
	}))
	defer srv.Close()
	d := schema.TestResourceDataRaw(t, resourceLiteLLMOrganization().Schema, nil)
	d.SetId("example")
	if err := resourceLiteLLMOrganizationRead(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatal(err)
	}
	var budgets map[string]map[string]float64
	if err := json.Unmarshal([]byte(d.Get("model_max_budget").(string)), &budgets); err != nil || budgets["example-model"]["max_budget"] != 50 {
		t.Fatalf("read-back model budget = %v, error = %v", budgets, err)
	}
	if got := d.Get("budget_id"); got != "example-budget" {
		t.Fatalf("budget_id = %v", got)
	}
}

func TestOrganizationMaxBudgetAlertEmailsCreateAndRead(t *testing.T) {
	var createPayload map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/organization/new":
			if err := json.NewDecoder(r.Body).Decode(&createPayload); err != nil {
				t.Fatalf("decode create payload: %v", err)
			}
			w.Write([]byte(`{"organization_id":"org-1"}`))
		case "/organization/info":
			w.Write([]byte(`[{"organization_id":"org-1","organization_alias":"acme","metadata":{"env":"prod","max_budget_alert_emails":{"50":["finance@example.com"],"100":["ops@example.com"]}}}]`))
		default:
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
	}))
	defer srv.Close()

	d := schema.TestResourceDataRaw(t, resourceLiteLLMOrganization().Schema, map[string]interface{}{
		"organization_alias":      "acme",
		"metadata":                map[string]interface{}{"env": "prod"},
		"max_budget_alert_emails": `{"50": "finance@example.com", "100": ["ops@example.com"]}`,
	})
	if err := resourceLiteLLMOrganizationCreate(d, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatal(err)
	}

	meta, ok := createPayload["metadata"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected metadata map in payload, got %#v", createPayload["metadata"])
	}
	if meta["env"] != "prod" {
		t.Fatalf("expected metadata.env = prod, got %#v", meta["env"])
	}
	alerts, ok := meta["max_budget_alert_emails"].(map[string]interface{})
	if !ok || len(alerts) != 2 {
		t.Fatalf("expected max_budget_alert_emails in metadata, got %#v", meta["max_budget_alert_emails"])
	}
	if got := d.Get("metadata").(map[string]interface{}); got["env"] != "prod" || len(got) != 1 {
		t.Fatalf("expected only string metadata in state, got %#v", got)
	}
	var readAlerts map[string][]string
	if err := json.Unmarshal([]byte(d.Get("max_budget_alert_emails").(string)), &readAlerts); err != nil {
		t.Fatalf("read-back max_budget_alert_emails invalid JSON: %v", err)
	}
	if len(readAlerts["50"]) != 1 || readAlerts["50"][0] != "finance@example.com" || len(readAlerts["100"]) != 1 || readAlerts["100"][0] != "ops@example.com" {
		t.Fatalf("unexpected read-back max_budget_alert_emails: %#v", readAlerts)
	}
}

func TestValidateOrganizationMaxBudgetAlertEmails(t *testing.T) {
	if _, errs := validateOrganizationMaxBudgetAlertEmails(`{"50":["finance@example.com"],"100":"ops@example.com, eng@example.com"}`, "max_budget_alert_emails"); len(errs) != 0 {
		t.Fatalf("expected valid config, got %v", errs)
	}
	for _, bad := range []string{
		`{"0":["a@example.com"]}`,
		`{"101":["a@example.com"]}`,
		`{"50":[]}`,
		`{"50":"   "}`,
		`not-json`,
	} {
		if _, errs := validateOrganizationMaxBudgetAlertEmails(bad, "max_budget_alert_emails"); len(errs) == 0 {
			t.Errorf("expected validation error for %s", bad)
		}
	}
	if !organizationMaxBudgetAlertEmailsEquivalent("max_budget_alert_emails", `{"50":["a@example.com","b@example.com"]}`, `{"50":"a@example.com, b@example.com"}`, nil) {
		t.Fatal("expected comma-separated and list forms to be equivalent")
	}
	if !organizationMaxBudgetAlertEmailsEquivalent("max_budget_alert_emails", "", "{}", nil) {
		t.Fatal("expected empty string and {} to be equivalent")
	}
	if !organizationMaxBudgetAlertEmailsEquivalent("max_budget_alert_emails", "{}", "", nil) {
		t.Fatal("expected {} and empty string to be equivalent")
	}
}

func TestOrganizationMaxBudgetAlertEmailsUpdateReplacesAndClearsViaV2(t *testing.T) {
	storedMeta := map[string]interface{}{
		"env":                     "prod",
		"max_budget_alert_emails": map[string]interface{}{"50": []interface{}{"finance@example.com"}, "80": []interface{}{"ops@example.com"}},
	}
	var v2Payloads []map[string]interface{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPatch && r.URL.Path == "/organization/update":
			w.Write([]byte(`{"organization_id":"org-1"}`))
		case r.Method == http.MethodPatch && r.URL.Path == "/v2/organization/org-1":
			var body map[string]interface{}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Fatalf("decode v2 patch payload: %v", err)
			}
			v2Payloads = append(v2Payloads, body)
			if meta, ok := body["metadata"].(map[string]interface{}); ok {
				storedMeta = meta
			}
			w.Write([]byte(`{"organization_id":"org-1"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/organization/info":
			resp, _ := json.Marshal([]map[string]interface{}{{
				"organization_id":    "org-1",
				"organization_alias": "acme",
				"metadata":           storedMeta,
			}})
			w.Write(resp)
		default:
			t.Fatalf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
	}))
	defer srv.Close()

	res := resourceLiteLLMOrganization()
	state := &terraform.InstanceState{
		ID: "org-1",
		Attributes: map[string]string{
			"organization_alias":      "acme",
			"metadata.env":            "prod",
			"metadata.%":              "1",
			"max_budget_alert_emails": `{"50":["finance@example.com"],"80":["ops@example.com"]}`,
		},
	}

	// Remove threshold 80, keeping threshold 50.
	diffDropOne := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"max_budget_alert_emails": {
				Old: `{"50":["finance@example.com"],"80":["ops@example.com"]}`,
				New: `{"50":["finance@example.com"]}`,
			},
		},
	}
	dDropOne, err := schema.InternalMap(res.Schema).Data(state, diffDropOne)
	if err != nil {
		t.Fatalf("build ResourceData: %v", err)
	}
	if err := resourceLiteLLMOrganizationUpdate(dDropOne, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if len(v2Payloads) != 1 {
		t.Fatalf("expected 1 v2 patch call, got %d", len(v2Payloads))
	}
	meta1 := v2Payloads[0]["metadata"].(map[string]interface{})
	if meta1["env"] != "prod" {
		t.Fatalf("expected existing metadata env=prod preserved, got %#v", meta1)
	}
	alerts1 := meta1["max_budget_alert_emails"].(map[string]interface{})
	if _, has80 := alerts1["80"]; has80 {
		t.Fatalf("expected threshold 80 removed, got %#v", alerts1)
	}
	if _, has50 := alerts1["50"]; !has50 {
		t.Fatalf("expected threshold 50 retained, got %#v", alerts1)
	}

	// Clear all thresholds.
	state2 := dDropOne.State()
	diffClear := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"max_budget_alert_emails": {
				Old:        `{"50":["finance@example.com"]}`,
				New:        "",
				NewRemoved: true,
			},
		},
	}
	dClear, err := schema.InternalMap(res.Schema).Data(state2, diffClear)
	if err != nil {
		t.Fatalf("build ResourceData: %v", err)
	}
	if err := resourceLiteLLMOrganizationUpdate(dClear, NewClient(srv.URL, "<API_KEY>", true)); err != nil {
		t.Fatalf("clear update failed: %v", err)
	}
	if len(v2Payloads) != 2 {
		t.Fatalf("expected 2 v2 patch calls, got %d", len(v2Payloads))
	}
	meta2 := v2Payloads[1]["metadata"].(map[string]interface{})
	if meta2["env"] != "prod" {
		t.Fatalf("expected existing metadata env=prod preserved on clear, got %#v", meta2)
	}
	if _, stillHasAlerts := meta2["max_budget_alert_emails"]; stillHasAlerts {
		t.Fatalf("expected max_budget_alert_emails deleted from metadata, got %#v", meta2)
	}
	if got := dClear.Get("max_budget_alert_emails").(string); got != "" {
		t.Fatalf("expected empty state after clearing alerts, got %q", got)
	}
}

func TestAccLiteLLMOrganization_basic(t *testing.T) {
	resource.Test(t, resource.TestCase{
		PreCheck:  func() { testAccPreCheck(t) },
		Providers: testAccProviders,
		Steps: []resource.TestStep{
			{
				Config: testAccLiteLLMOrganizationConfig("test-org", "test-org-alias"),
				Check: resource.ComposeTestCheckFunc(
					testAccCheckLiteLLMOrganizationExists("litellm_organization.test"),
					resource.TestCheckResourceAttr("litellm_organization.test", "organization_alias", "test-org-alias"),
					resource.TestCheckResourceAttr("litellm_organization.test", "max_budget", "100"),
				),
			},
		},
	})
}

func testAccCheckLiteLLMOrganizationExists(n string) resource.TestCheckFunc {
	return func(s *terraform.State) error {
		rs, ok := s.RootModule().Resources[n]
		if !ok {
			return fmt.Errorf("Not found: %s", n)
		}

		if rs.Primary.ID == "" {
			return fmt.Errorf("No ID is set")
		}

		return nil
	}
}

func testAccLiteLLMOrganizationConfig(name, alias string) string {
	return fmt.Sprintf(`
resource "litellm_model" "test_model" {
  model_name          = "gpt-3.5-turbo"
  custom_llm_provider = "openai"
  base_model          = "gpt-3.5-turbo"
}

resource "litellm_organization" "test" {
  organization_alias = "%s"
  max_budget         = 100.0
  budget_duration    = "30d"
  
  depends_on = [litellm_model.test_model]
}
`, alias)
}
