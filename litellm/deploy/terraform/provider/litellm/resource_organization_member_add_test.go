package litellm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/resource"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func TestAccLiteLLMOrganizationMemberAdd_basic(t *testing.T) {
	resource.Test(t, resource.TestCase{
		PreCheck:  func() { testAccPreCheck(t) },
		Providers: testAccProviders,
		Steps: []resource.TestStep{
			{
				Config: testAccLiteLLMOrganizationMemberAddConfig("test-org-bulk", "bulk-user-1", "bulk-user-2"),
				Check: resource.ComposeTestCheckFunc(
					testAccCheckLiteLLMOrganizationMemberAddExists("litellm_organization_member_add.test_members"),
					resource.TestCheckResourceAttr("litellm_organization_member_add.test_members", "member.#", "2"),
				),
			},
		},
	})
}

func testAccCheckLiteLLMOrganizationMemberAddExists(n string) resource.TestCheckFunc {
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

func testAccLiteLLMOrganizationMemberAddConfig(orgAlias, user1, user2 string) string {
	return fmt.Sprintf(`
resource "litellm_model" "test_model" {
  model_name          = "gpt-3.5-turbo"
  custom_llm_provider = "openai"
  base_model          = "gpt-3.5-turbo"
}

resource "litellm_organization" "test_org_bulk" {
  organization_alias = "%s"
  max_budget         = 100.0
  budget_duration    = "30d"
  
  depends_on = [litellm_model.test_model]
}

resource "litellm_organization_member_add" "test_members" {
  organization_id = litellm_organization.test_org_bulk.id
  
  member {
    user_id    = "%s"
    user_email = "%s@example.com"
    role       = "org_admin"
  }

  member {
    user_id    = "%s"
    user_email = "%s@example.com"
    role       = "internal_user"
  }
}
`, orgAlias, user1, user1, user2, user2)
}

func TestOrganizationMemberAddBudgetPayloads(t *testing.T) {
	type recordedCall struct {
		method string
		path   string
		body   map[string]interface{}
	}
	var calls []recordedCall
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]interface{}
		_ = json.Unmarshal(raw, &body)
		calls = append(calls, recordedCall{method: r.Method, path: r.URL.Path, body: body})
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	client := NewClient(srv.URL, "test-key", true)
	res := resourceLiteLLMOrganizationMemberAdd()

	// Create with max_budget_in_organization sends it on /organization/member_add.
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"organization_id":            "org-1",
		"max_budget_in_organization": 40.0,
		"member": []interface{}{
			map[string]interface{}{
				"user_id": "user-1",
				"role":    "internal_user",
			},
		},
	})
	if err := resourceLiteLLMOrganizationMemberAddCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if len(calls) != 1 || calls[0].method != "POST" || calls[0].path != "/organization/member_add" {
		t.Fatalf("unexpected create calls: %+v", calls)
	}
	if got := calls[0].body["max_budget_in_organization"]; got != 40.0 {
		t.Fatalf("create max_budget_in_organization = %v, want 40", got)
	}

	// Create without max_budget_in_organization omits it.
	calls = nil
	dNoBudget := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"organization_id": "org-1",
		"member": []interface{}{
			map[string]interface{}{
				"user_id": "user-1",
				"role":    "internal_user",
			},
		},
	})
	if err := resourceLiteLLMOrganizationMemberAddCreate(dNoBudget, client); err != nil {
		t.Fatalf("create without budget failed: %v", err)
	}
	if _, ok := calls[0].body["max_budget_in_organization"]; ok {
		t.Fatalf("create without budget should omit max_budget_in_organization, got %+v", calls[0].body)
	}

	// Update when max_budget_in_organization changes updates existing members via /organization/member_update
	// and sends the budget for newly added members via /organization/member_add.
	calls = nil
	setHash := res.Schema["member"].Set
	if setHash == nil {
		setHash = schema.HashResource(res.Schema["member"].Elem.(*schema.Resource))
	}
	m1 := map[string]interface{}{"user_id": "user-1", "user_email": "", "role": "internal_user"}
	h1 := fmt.Sprintf("%d", setHash(m1))

	state := &terraform.InstanceState{
		ID: "org-1",
		Attributes: map[string]string{
			"organization_id":              "org-1",
			"max_budget_in_organization":   "10",
			"member.#":                     "1",
			"member." + h1 + ".user_id":    "user-1",
			"member." + h1 + ".user_email": "",
			"member." + h1 + ".role":       "internal_user",
		},
	}
	cfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"organization_id":            "org-1",
		"max_budget_in_organization": 25.0,
		"member": []interface{}{
			map[string]interface{}{"user_id": "user-1", "role": "internal_user"},
			map[string]interface{}{"user_id": "user-2", "role": "org_admin"},
		},
	})
	diff, err := res.Diff(context.Background(), state, cfg, client)
	if err != nil {
		t.Fatalf("compute diff: %v", err)
	}
	dUpdate, err := schema.InternalMap(res.Schema).Data(state, diff)
	if err != nil {
		t.Fatalf("build update ResourceData: %v", err)
	}
	if err := resourceLiteLLMOrganizationMemberAddUpdate(dUpdate, client); err != nil {
		t.Fatalf("update failed: %v", err)
	}

	var sawUpdate, sawAdd bool
	for _, c := range calls {
		switch c.path {
		case "/organization/member_update":
			sawUpdate = true
			if c.body["user_id"] != "user-1" || c.body["max_budget_in_organization"] != 25.0 {
				t.Fatalf("unexpected member_update payload: %+v", c.body)
			}
		case "/organization/member_add":
			sawAdd = true
			if c.body["max_budget_in_organization"] != 25.0 {
				t.Fatalf("unexpected member_add payload: %+v", c.body)
			}
		}
	}
	if !sawUpdate || !sawAdd {
		t.Fatalf("expected both member_update and member_add calls, got %+v", calls)
	}

	// Removing max_budget_in_organization fails instead of silently leaving the old budget on the proxy.
	calls = nil
	clearCfg := terraform.NewResourceConfigRaw(map[string]interface{}{
		"organization_id": "org-1",
		"member": []interface{}{
			map[string]interface{}{"user_id": "user-1", "role": "internal_user"},
		},
	})
	clearDiff, err := res.Diff(context.Background(), state, clearCfg, client)
	if err != nil {
		t.Fatalf("compute clear diff: %v", err)
	}
	dClear, err := schema.InternalMap(res.Schema).Data(state, clearDiff)
	if err != nil {
		t.Fatalf("build clear ResourceData: %v", err)
	}
	if err := resourceLiteLLMOrganizationMemberAddUpdate(dClear, client); err == nil {
		t.Fatal("expected error when removing max_budget_in_organization on update")
	}
	if len(calls) != 0 {
		t.Fatalf("expected no API call when rejecting budget removal, got %+v", calls)
	}
}
