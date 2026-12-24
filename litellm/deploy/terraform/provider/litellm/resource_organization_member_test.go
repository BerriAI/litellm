package litellm

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/resource"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/terraform"
)

func TestAccLiteLLMOrganizationMember_basic(t *testing.T) {
	resource.Test(t, resource.TestCase{
		PreCheck:  func() { testAccPreCheck(t) },
		Providers: testAccProviders,
		Steps: []resource.TestStep{
			{
				Config: testAccLiteLLMOrganizationMemberConfig("test-org-member", "test-user-1"),
				Check: resource.ComposeTestCheckFunc(
					testAccCheckLiteLLMOrganizationMemberExists("litellm_organization_member.test_member"),
					resource.TestCheckResourceAttr("litellm_organization_member.test_member", "role", "org_admin"),
					resource.TestCheckResourceAttr("litellm_organization_member.test_member", "user_id", "test-user-1"),
				),
			},
		},
	})
}

func testAccCheckLiteLLMOrganizationMemberExists(n string) resource.TestCheckFunc {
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

func testAccLiteLLMOrganizationMemberConfig(orgAlias, userID string) string {
	return fmt.Sprintf(`
resource "litellm_model" "test_model" {
  model_name          = "gpt-3.5-turbo"
  custom_llm_provider = "openai"
  base_model          = "gpt-3.5-turbo"
}

resource "litellm_organization" "test_org" {
  organization_alias = "%s"
  max_budget         = 100.0
  budget_duration    = "30d"
  
  depends_on = [litellm_model.test_model]
}

resource "litellm_organization_member" "test_member" {
  organization_id = litellm_organization.test_org.id
  user_id         = "%s"
  user_email      = "%s@example.com"
  role            = "org_admin"
}
`, orgAlias, userID, userID)
}

func TestOrganizationMemberBudgetAndEmailPayloads(t *testing.T) {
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
	res := resourceLiteLLMOrganizationMember()

	// Create with max_budget_in_organization set and user_email omitted.
	d := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"organization_id":            "org-1",
		"user_id":                    "user-1",
		"role":                       "internal_user",
		"max_budget_in_organization": 25.5,
	})
	if err := resourceLiteLLMOrganizationMemberCreate(d, client); err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if len(calls) != 1 || calls[0].method != "POST" || calls[0].path != "/organization/member_add" {
		t.Fatalf("unexpected create calls: %+v", calls)
	}
	if got := calls[0].body["max_budget_in_organization"]; got != 25.5 {
		t.Fatalf("create max_budget_in_organization = %v, want 25.5", got)
	}
	members := calls[0].body["member"].([]interface{})
	memberObj := members[0].(map[string]interface{})
	if _, hasEmail := memberObj["user_email"]; hasEmail {
		t.Fatalf("create should omit empty user_email, got %v", memberObj)
	}

	// Create with explicit 0 budget via raw config sends 0; omitted budget is not sent.
	attrTypes := res.CoreConfigSchema().ImpliedType().AttributeTypes()
	makeRaw := func(budget cty.Value) *schema.ResourceData {
		t.Helper()
		vals := make(map[string]cty.Value, len(attrTypes))
		for name, ty := range attrTypes {
			vals[name] = cty.NullVal(ty)
		}
		vals["organization_id"] = cty.StringVal("org-1")
		vals["user_id"] = cty.StringVal("user-2")
		vals["role"] = cty.StringVal("org_admin")
		vals["max_budget_in_organization"] = budget
		diff := &terraform.InstanceDiff{
			Attributes: map[string]*terraform.ResourceAttrDiff{
				"organization_id": {New: "org-1"},
				"user_id":         {New: "user-2"},
				"role":            {New: "org_admin"},
			},
			RawConfig: cty.ObjectVal(vals),
		}
		if !budget.IsNull() {
			diff.Attributes["max_budget_in_organization"] = &terraform.ResourceAttrDiff{New: "0"}
		}
		rd, err := schema.InternalMap(res.Schema).Data(nil, diff)
		if err != nil {
			t.Fatalf("build ResourceData: %v", err)
		}
		return rd
	}

	calls = nil
	if err := resourceLiteLLMOrganizationMemberCreate(makeRaw(cty.NumberFloatVal(0)), client); err != nil {
		t.Fatalf("create zero budget failed: %v", err)
	}
	if got, ok := calls[0].body["max_budget_in_organization"]; !ok || got != float64(0) {
		t.Fatalf("explicit 0 budget must be sent, got %+v", calls[0].body)
	}

	calls = nil
	if err := resourceLiteLLMOrganizationMemberCreate(makeRaw(cty.NullVal(cty.Number)), client); err != nil {
		t.Fatalf("create omitted budget failed: %v", err)
	}
	if _, ok := calls[0].body["max_budget_in_organization"]; ok {
		t.Fatalf("omitted budget must not be sent, got %+v", calls[0].body)
	}

	// Update with budget set sends max_budget_in_organization and omits empty user_email.
	calls = nil
	dUpdate := schema.TestResourceDataRaw(t, res.Schema, map[string]interface{}{
		"organization_id":            "org-1",
		"user_id":                    "user-1",
		"role":                       "org_admin",
		"max_budget_in_organization": 50.0,
	})
	dUpdate.SetId("org-1:user-1")
	if err := resourceLiteLLMOrganizationMemberUpdate(dUpdate, client); err != nil {
		t.Fatalf("update failed: %v", err)
	}
	if len(calls) != 1 || calls[0].method != "PATCH" || calls[0].path != "/organization/member_update" {
		t.Fatalf("unexpected update calls: %+v", calls)
	}
	if got := calls[0].body["max_budget_in_organization"]; got != 50.0 {
		t.Fatalf("update max_budget_in_organization = %v, want 50", got)
	}
	if _, hasEmail := calls[0].body["user_email"]; hasEmail {
		t.Fatalf("update should omit empty user_email, got %v", calls[0].body)
	}

	// Removing max_budget_in_organization fails instead of silently leaving the old budget on the proxy.
	calls = nil
	clearVals := make(map[string]cty.Value, len(attrTypes))
	for name, ty := range attrTypes {
		clearVals[name] = cty.NullVal(ty)
	}
	clearVals["organization_id"] = cty.StringVal("org-1")
	clearVals["user_id"] = cty.StringVal("user-1")
	clearVals["role"] = cty.StringVal("org_admin")
	clearState := &terraform.InstanceState{
		ID: "org-1:user-1",
		Attributes: map[string]string{
			"organization_id":            "org-1",
			"user_id":                    "user-1",
			"role":                       "org_admin",
			"max_budget_in_organization": "50",
		},
	}
	clearDiff := &terraform.InstanceDiff{
		Attributes: map[string]*terraform.ResourceAttrDiff{
			"max_budget_in_organization": {Old: "50", New: "0", NewRemoved: true},
		},
		RawConfig: cty.ObjectVal(clearVals),
	}
	dClear, err := schema.InternalMap(res.Schema).Data(clearState, clearDiff)
	if err != nil {
		t.Fatalf("build clear ResourceData: %v", err)
	}
	if err := resourceLiteLLMOrganizationMemberUpdate(dClear, client); err == nil {
		t.Fatal("expected error when removing max_budget_in_organization on update")
	}
	if len(calls) != 0 {
		t.Fatalf("expected no API call when rejecting budget removal, got %+v", calls)
	}

	// Delete omits empty user_email.
	calls = nil
	if err := resourceLiteLLMOrganizationMemberDelete(dUpdate, client); err != nil {
		t.Fatalf("delete failed: %v", err)
	}
	if len(calls) != 1 || calls[0].method != "DELETE" || calls[0].path != "/organization/member_delete" {
		t.Fatalf("unexpected delete calls: %+v", calls)
	}
	if _, hasEmail := calls[0].body["user_email"]; hasEmail {
		t.Fatalf("delete should omit empty user_email, got %v", calls[0].body)
	}
}
