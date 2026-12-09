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
