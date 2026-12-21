package litellm

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"strconv"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

func resourceLiteLLMTeamMember() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMTeamMemberCreate,
		Read:   resourceLiteLLMTeamMemberRead,
		Update: resourceLiteLLMTeamMemberUpdate,
		Delete: resourceLiteLLMTeamMemberDelete,

		Schema: map[string]*schema.Schema{
			"team_id": {
				Type:     schema.TypeString,
				Required: true,
			},
			"user_id": {
				Type:     schema.TypeString,
				Required: true,
			},
			"user_email": {
				Type:     schema.TypeString,
				Required: true,
			},
			"role": {
				Type:     schema.TypeString,
				Required: true,
				ValidateFunc: validation.StringInSlice([]string{
					"org_admin",
					"internal_user",
					"internal_user_viewer",
					"admin",
					"user",
				}, false),
			},
			"max_budget_in_team": {
				Type:         schema.TypeString,
				Optional:     true,
				ValidateFunc: validateTeamMemberBudget,
				DiffSuppressFunc: func(_, old, new string, _ *schema.ResourceData) bool {
					oldBudget, oldErr := parseTeamMemberBudget(old)
					newBudget, newErr := parseTeamMemberBudget(new)
					return oldErr == nil && newErr == nil && oldBudget == newBudget
				},
			},
		},
	}
}

func resourceLiteLLMTeamMemberCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	maxBudget, err := teamMemberBudget(d)
	if err != nil {
		return err
	}

	memberData := map[string]interface{}{
		"member": []map[string]interface{}{
			{
				"role":       d.Get("role").(string),
				"user_id":    d.Get("user_id").(string),
				"user_email": d.Get("user_email").(string),
			},
		},
		"team_id": d.Get("team_id").(string),
	}
	if maxBudget != nil {
		memberData["max_budget_in_team"] = *maxBudget
	}

	log.Printf("[DEBUG] Create team member request payload: %+v", memberData)

	resp, err := MakeRequest(client, "POST", "/team/member_add", memberData)
	if err != nil {
		return fmt.Errorf("error creating team member: %v", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "creating team member"); err != nil {
		return err
	}

	if maxBudget != nil && !memberAddCreatedMembership(resp.Body) {
		budgetResp, err := MakeRequest(client, "POST", "/team/member_update", map[string]interface{}{
			"team_id":            d.Get("team_id").(string),
			"user_id":            d.Get("user_id").(string),
			"max_budget_in_team": *maxBudget,
		})
		if err != nil {
			return fmt.Errorf("error setting team member budget: %v", err)
		}
		defer budgetResp.Body.Close()

		if err := handleResponse(budgetResp, "setting team member budget"); err != nil {
			return err
		}
	}

	// Set a composite ID since there's no specific member ID returned
	d.SetId(fmt.Sprintf("%s:%s", d.Get("team_id").(string), d.Get("user_id").(string)))

	log.Printf("[INFO] Team member created with ID: %s", d.Id())

	return resourceLiteLLMTeamMemberRead(d, m)
}

func parseTeamMemberBudget(raw string) (float64, error) {
	budget, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(budget) || math.IsInf(budget, 0) {
		return 0, fmt.Errorf("max_budget_in_team must be a finite number, got %q", raw)
	}
	return budget, nil
}

func validateTeamMemberBudget(v interface{}, _ string) ([]string, []error) {
	if _, err := parseTeamMemberBudget(v.(string)); err != nil {
		return nil, []error{err}
	}
	return nil, nil
}

func teamMemberBudget(d *schema.ResourceData) (*float64, error) {
	raw := d.Get("max_budget_in_team").(string)
	if raw == "" {
		return nil, nil
	}
	budget, err := parseTeamMemberBudget(raw)
	if err != nil {
		return nil, err
	}
	return &budget, nil
}

func memberAddCreatedMembership(body io.Reader) bool {
	var added struct {
		UpdatedTeamMemberships []json.RawMessage `json:"updated_team_memberships"`
	}
	return json.NewDecoder(body).Decode(&added) == nil && len(added.UpdatedTeamMemberships) > 0
}

func resourceLiteLLMTeamMemberRead(d *schema.ResourceData, m interface{}) error {
	// There's no specific endpoint to read a single team member
	// We might need to read the entire team and find the member
	// For now, we'll just return the data we have in the state
	log.Printf("[INFO] Reading team member with ID: %s", d.Id())
	return nil
}

func resourceLiteLLMTeamMemberUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	updateData := map[string]interface{}{
		"user_id":    d.Get("user_id").(string),
		"user_email": d.Get("user_email").(string),
		"team_id":    d.Get("team_id").(string),
		"role":       d.Get("role").(string),
	}
	maxBudget, err := teamMemberBudget(d)
	if err != nil {
		return err
	}
	if maxBudget != nil {
		updateData["max_budget_in_team"] = *maxBudget
	} else if d.HasChange("max_budget_in_team") {
		updateData["max_budget_in_team"] = nil
	}

	log.Printf("[DEBUG] Update team member request payload: %+v", updateData)

	resp, err := MakeRequest(client, "POST", "/team/member_update", updateData)
	if err != nil {
		return fmt.Errorf("error updating team member: %v", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "updating team member"); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully updated team member with ID: %s", d.Id())

	return resourceLiteLLMTeamMemberRead(d, m)
}

func resourceLiteLLMTeamMemberDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	deleteData := map[string]interface{}{
		"user_id":    d.Get("user_id").(string),
		"user_email": d.Get("user_email").(string),
		"team_id":    d.Get("team_id").(string),
	}

	log.Printf("[DEBUG] Delete team member request payload: %+v", deleteData)

	resp, err := MakeRequest(client, "POST", "/team/member_delete", deleteData)
	if err != nil {
		return fmt.Errorf("error deleting team member: %v", err)
	}
	defer resp.Body.Close()

	if err := handleTeamMemberDeleteResponse(resp); err != nil {
		return err
	}

	log.Printf("[INFO] Successfully deleted team member with ID: %s", d.Id())

	d.SetId("")
	return nil
}

func handleTeamMemberDeleteResponse(resp *http.Response) error {
	if resp.StatusCode != http.StatusBadRequest {
		return handleResponse(resp, "deleting team member")
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("error reading team member delete response: %w", err)
	}
	var parsed struct {
		Detail struct {
			Error string `json:"error"`
		} `json:"detail"`
	}
	if json.Unmarshal(body, &parsed) == nil && parsed.Detail.Error == "User not found in team" {
		log.Printf("[WARN] Team member already removed: %s", resp.Status)
		return nil
	}
	return fmt.Errorf("error deleting team member: %s - %s", resp.Status, redactResponseBody(body))
}
