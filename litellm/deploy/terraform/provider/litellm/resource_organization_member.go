package litellm

import (
	"context"
	"fmt"
	"log"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

func resourceLiteLLMOrganizationMember() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMOrganizationMemberCreate,
		Read:   resourceLiteLLMOrganizationMemberRead,
		Update: resourceLiteLLMOrganizationMemberUpdate,
		Delete: resourceLiteLLMOrganizationMemberDelete,

		CustomizeDiff: rejectClearingOrgMemberBudget,

		Schema: map[string]*schema.Schema{
			"organization_id": {
				Type:     schema.TypeString,
				Required: true,
			},
			"user_id": {
				Type:     schema.TypeString,
				Required: true,
			},
			"user_email": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"role": {
				Type:     schema.TypeString,
				Required: true,
				ValidateFunc: validation.StringInSlice([]string{
					"org_admin",
					"internal_user",
					"internal_user_viewer",
				}, false),
			},
			"max_budget_in_organization": {
				Type:         schema.TypeFloat,
				Optional:     true,
				ValidateFunc: validation.FloatAtLeast(0),
				Description:  "Maximum budget in USD for the member within this organization",
			},
		},
	}
}

func rejectClearingOrgMemberBudget(_ context.Context, d *schema.ResourceDiff, _ interface{}) error {
	if d.Id() == "" || !d.HasChange("max_budget_in_organization") {
		return nil
	}
	raw := d.GetRawConfig()
	if raw == cty.NilVal || raw.IsNull() || !raw.IsKnown() {
		return nil
	}
	budget := raw.GetAttr("max_budget_in_organization")
	if budget.IsKnown() && budget.IsNull() {
		return fmt.Errorf("removing max_budget_in_organization is not supported by /organization/member_update; set a new budget value or recreate the organization membership")
	}
	return nil
}

func orgMemberMaxBudgetConfigured(d *schema.ResourceData) (float64, bool) {
	if configured, hasRaw := attrConfigured(d, "max_budget_in_organization"); hasRaw {
		if !configured {
			return 0, false
		}
		return d.Get("max_budget_in_organization").(float64), true
	}
	if v, ok := d.GetOk("max_budget_in_organization"); ok {
		return v.(float64), true
	}
	return 0, false
}

func resourceLiteLLMOrganizationMemberCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	memberEntry := map[string]interface{}{
		"role":    d.Get("role").(string),
		"user_id": d.Get("user_id").(string),
	}
	if email := d.Get("user_email").(string); email != "" {
		memberEntry["user_email"] = email
	}

	memberData := map[string]interface{}{
		"member":          []map[string]interface{}{memberEntry},
		"organization_id": d.Get("organization_id").(string),
	}
	if budget, ok := orgMemberMaxBudgetConfigured(d); ok {
		memberData["max_budget_in_organization"] = budget
	}

	log.Printf("[DEBUG] Create organization member request payload: %+v", memberData)

	resp, err := client.AddOrganizationMember(memberData)
	if err != nil {
		return fmt.Errorf("error creating organization member: %v", err)
	}

	log.Printf("[DEBUG] Create organization member response: %+v", resp)

	// Set a composite ID since there's no specific member ID returned
	d.SetId(fmt.Sprintf("%s:%s", d.Get("organization_id").(string), d.Get("user_id").(string)))

	log.Printf("[INFO] Organization member created with ID: %s", d.Id())

	return resourceLiteLLMOrganizationMemberRead(d, m)
}

func resourceLiteLLMOrganizationMemberRead(d *schema.ResourceData, m interface{}) error {
	// There's no specific endpoint to read a single organization member
	// We'll just return the data we have in the state
	log.Printf("[INFO] Reading organization member with ID: %s", d.Id())
	return nil
}

func resourceLiteLLMOrganizationMemberUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	updateData := map[string]interface{}{
		"user_id":         d.Get("user_id").(string),
		"organization_id": d.Get("organization_id").(string),
		"role":            d.Get("role").(string),
	}
	if email := d.Get("user_email").(string); email != "" {
		updateData["user_email"] = email
	}
	if budget, ok := orgMemberMaxBudgetConfigured(d); ok {
		updateData["max_budget_in_organization"] = budget
	} else if d.HasChange("max_budget_in_organization") {
		return fmt.Errorf("removing max_budget_in_organization is not supported by /organization/member_update; set a new budget value or recreate the organization membership")
	}

	log.Printf("[DEBUG] Update organization member request payload: %+v", updateData)

	resp, err := client.UpdateOrganizationMember(updateData)
	if err != nil {
		return fmt.Errorf("error updating organization member: %v", err)
	}

	log.Printf("[DEBUG] Update organization member response: %+v", resp)

	log.Printf("[INFO] Successfully updated organization member with ID: %s", d.Id())

	return resourceLiteLLMOrganizationMemberRead(d, m)
}

func resourceLiteLLMOrganizationMemberDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	deleteData := map[string]interface{}{
		"user_id":         d.Get("user_id").(string),
		"organization_id": d.Get("organization_id").(string),
	}
	if email := d.Get("user_email").(string); email != "" {
		deleteData["user_email"] = email
	}

	log.Printf("[DEBUG] Delete organization member request payload: %+v", deleteData)

	_, err := client.DeleteOrganizationMember(deleteData)
	if err != nil {
		return fmt.Errorf("error deleting organization member: %v", err)
	}

	log.Printf("[INFO] Successfully deleted organization member with ID: %s", d.Id())

	d.SetId("")
	return nil
}
