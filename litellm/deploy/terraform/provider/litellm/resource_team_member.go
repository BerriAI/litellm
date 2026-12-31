package litellm

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

func resourceLiteLLMTeamMember() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMTeamMemberCreate,
		Read:   resourceLiteLLMTeamMemberRead,
		Update: resourceLiteLLMTeamMemberUpdate,
		Delete: resourceLiteLLMTeamMemberDelete,

		CustomizeDiff: trackMemberBudgetConfigured,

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
				Type:     schema.TypeFloat,
				Optional: true,
			},
			memberBudgetConfiguredAttr: {
				Type:        schema.TypeBool,
				Computed:    true,
				Description: "Whether max_budget_in_team is set in the configuration. Terraform stores an unset budget and an explicit 0 as the same value, so this is what lets the provider tell them apart.",
			},
		},
	}
}

func resourceLiteLLMTeamMemberCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	maxBudget := configuredKeyFloat(d, "max_budget_in_team")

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
	applyMemberBudget(d, memberData)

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

	return readAfterMemberAdd(d, m, resourceLiteLLMTeamMemberRead)
}

// The members are on the team by the time this read runs. Failing the create
// here taints the resource, and the next apply then removes and re-adds every
// member, which resets their team spend. The configured values stay in state
// and the next refresh reads the proxy again.
func readAfterMemberAdd(d *schema.ResourceData, m interface{}, read schema.ReadFunc) error {
	if err := read(d, m); err != nil {
		log.Printf("[WARN] Team members %s were added but could not be read back: %v", d.Id(), err)
	}
	return nil
}

func memberAddCreatedMembership(body io.Reader) bool {
	var added struct {
		UpdatedTeamMemberships []json.RawMessage `json:"updated_team_memberships"`
	}
	return json.NewDecoder(body).Decode(&added) == nil && len(added.UpdatedTeamMemberships) > 0
}

func resourceLiteLLMTeamMemberRead(d *schema.ResourceData, m interface{}) error {
	roster, err := getTeamRoster(m.(*Client), d.Get("team_id").(string))
	if err != nil {
		return err
	}
	if roster == nil {
		log.Printf("[WARN] Team for team member %s not found, removing from state", d.Id())
		d.SetId("")
		return nil
	}
	member := roster.findMember(d.Get("user_id").(string), d.Get("user_email").(string))
	if member == nil {
		log.Printf("[WARN] Team member %s not found in team, removing from state", d.Id())
		d.SetId("")
		return nil
	}

	if err := d.Set("role", member.Role); err != nil {
		return err
	}
	// An empty configured email is never sent to the proxy, so storing the
	// proxy's email for it would plan the same change on every run.
	if member.UserEmail != "" && d.Get("user_email").(string) != "" {
		if err := d.Set("user_email", member.UserEmail); err != nil {
			return err
		}
	}
	if !isManagedSetting(d, "max_budget_in_team") || !roster.reportsSettingsFor(member) {
		return nil
	}
	return setMemberBudget(d, roster.settingsFor(member).MaxBudget)
}

// A setting is refreshed only while the configuration sets it. A budget of 0 is
// a real setting that GetOk reports as unset, so the budget goes by its
// configured flag, which state written before that flag existed does not have.
func isManagedSetting(d *schema.ResourceData, key string) bool {
	if key == "max_budget_in_team" && d.Get(memberBudgetConfiguredAttr).(bool) {
		return true
	}
	_, ok := d.GetOk(key)
	return ok
}

// A member whose budget was cleared on the proxy has no cap, which a stored 0
// cannot say, so the configured flag is dropped and the next plan sets the
// budget again.
func setMemberBudget(d *schema.ResourceData, budget *float64) error {
	if budget != nil {
		return d.Set("max_budget_in_team", *budget)
	}
	if err := d.Set("max_budget_in_team", 0); err != nil {
		return err
	}
	return d.Set(memberBudgetConfiguredAttr, false)
}

type teamRosterMember struct {
	UserID    string `json:"user_id"`
	UserEmail string `json:"user_email"`
	Role      string `json:"role"`
}

type teamMemberSettings struct {
	MaxBudget      *float64 `json:"max_budget"`
	TPMLimit       int      `json:"tpm_limit"`
	RPMLimit       int      `json:"rpm_limit"`
	BudgetDuration string   `json:"budget_duration"`
	AllowedModels  []string `json:"allowed_models"`
}

type teamRoster struct {
	TeamInfo struct {
		MembersWithRoles []teamRosterMember `json:"members_with_roles"`
	} `json:"team_info"`
	TeamMemberships []struct {
		UserID      string          `json:"user_id"`
		BudgetTable json.RawMessage `json:"litellm_budget_table"`
	} `json:"team_memberships"`
}

// Long enough for a large team on a slow proxy, short enough that a proxy that
// accepts the connection and never answers fails the refresh instead of
// hanging it.
var teamRosterTimeout = 60 * time.Second

func getTeamRoster(client *Client, teamID string) (*teamRoster, error) {
	resp, err := MakeRequest(client.withTimeout(teamRosterTimeout), "GET", fmt.Sprintf("%s?team_id=%s", endpointTeamInfo, url.QueryEscape(teamID)), nil)
	if err != nil {
		return nil, fmt.Errorf("error reading team members: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if err := handleResponse(resp, "reading team members"); err != nil {
		return nil, err
	}

	var roster teamRoster
	if err := json.NewDecoder(resp.Body).Decode(&roster); err != nil {
		return nil, fmt.Errorf("error decoding team info response: %w", err)
	}
	for _, membership := range roster.TeamMemberships {
		if len(membership.BudgetTable) == 0 {
			continue
		}
		if err := json.Unmarshal(membership.BudgetTable, &teamMemberSettings{}); err != nil {
			return nil, fmt.Errorf("error decoding team info response: %w", err)
		}
	}
	return &roster, nil
}

func (r *teamRoster) findMember(userID, userEmail string) *teamRosterMember {
	for i := range r.TeamInfo.MembersWithRoles {
		member := &r.TeamInfo.MembersWithRoles[i]
		if userID != "" {
			if member.UserID == userID {
				return member
			}
			continue
		}
		if userEmail != "" && strings.EqualFold(member.UserEmail, userEmail) {
			return member
		}
	}
	return nil
}

// A proxy that leaves team_memberships or a membership's litellm_budget_table
// out of the response says nothing about the member's settings, which is not
// the same as the member having none.
func (r *teamRoster) reportsSettingsFor(member *teamRosterMember) bool {
	if r.TeamMemberships == nil {
		return false
	}
	for _, membership := range r.TeamMemberships {
		if membership.UserID == member.UserID {
			return membership.BudgetTable != nil
		}
	}
	return true
}

func (r *teamRoster) settingsFor(member *teamRosterMember) teamMemberSettings {
	settings := teamMemberSettings{}
	for _, membership := range r.TeamMemberships {
		if membership.UserID == member.UserID {
			if len(membership.BudgetTable) > 0 {
				_ = json.Unmarshal(membership.BudgetTable, &settings)
			}
			break
		}
	}
	if settings.AllowedModels == nil {
		settings.AllowedModels = []string{}
	}
	return settings
}

func resourceLiteLLMTeamMemberUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	if recordsMemberBudgetConfigured(d) && !d.HasChangesExcept(memberBudgetConfiguredAttr) {
		log.Printf("[INFO] Recorded %s for team member %s, nothing to send", memberBudgetConfiguredAttr, d.Id())
		return nil
	}

	updateData := map[string]interface{}{
		"user_id":    d.Get("user_id").(string),
		"user_email": d.Get("user_email").(string),
		"team_id":    d.Get("team_id").(string),
		"role":       d.Get("role").(string),
	}
	applyMemberBudgetUpdate(d, updateData)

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

// teamMemberDeletePayload leaves an empty email out, because the proxy removes
// every member whose stored email equals the one in the request.
func teamMemberDeletePayload(teamID, userID, userEmail string) map[string]interface{} {
	if userEmail == "" {
		return map[string]interface{}{"user_id": userID, "team_id": teamID}
	}
	return map[string]interface{}{"user_id": userID, "user_email": userEmail, "team_id": teamID}
}

func resourceLiteLLMTeamMemberDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	deleteData := teamMemberDeletePayload(d.Get("team_id").(string), d.Get("user_id").(string), d.Get("user_email").(string))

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
