package litellm

import (
	"context"
	"fmt"
	"log"
	"reflect"
	"sort"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/customdiff"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

func resourceLiteLLMTeamMemberAdd() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMTeamMemberAddCreate,
		Read:   resourceLiteLLMTeamMemberAddRead,
		Update: resourceLiteLLMTeamMemberAddUpdate,
		Delete: resourceLiteLLMTeamMemberAddDelete,

		CustomizeDiff: customdiff.All(trackMemberBudgetConfigured, planMemberSettingsInSync),

		Schema: map[string]*schema.Schema{
			"team_id": {
				Type:     schema.TypeString,
				Required: true,
				ForceNew: true,
			},
			"member": {
				Type:     schema.TypeSet,
				Required: true,
				Elem: &schema.Resource{
					Schema: map[string]*schema.Schema{
						"user_id": {
							Type:     schema.TypeString,
							Optional: true,
						},
						"user_email": {
							Type:     schema.TypeString,
							Optional: true,
						},
						"role": {
							Type:     schema.TypeString,
							Required: true,
							ValidateFunc: validation.StringInSlice([]string{
								"admin",
								"user",
							}, false),
						},
					},
				},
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
			memberSettingsInSyncAttr: {
				Type:        schema.TypeBool,
				Computed:    true,
				Description: "Whether every member has the same value for the settings this resource sets. Refresh stores false when they differ, and the next apply writes the configured settings to every member.",
			},
			"tpm_limit": {
				Type:     schema.TypeInt,
				Optional: true,
			},
			"rpm_limit": {
				Type:     schema.TypeInt,
				Optional: true,
			},
			"budget_duration": {
				Type:     schema.TypeString,
				Optional: true,
			},
			"allowed_models": {
				Type:     schema.TypeList,
				Optional: true,
				Elem:     &schema.Schema{Type: schema.TypeString},
			},
		},
	}
}

func expandAllowedModels(raw []interface{}) []string {
	models := make([]string, 0, len(raw))
	for _, m := range raw {
		models = append(models, m.(string))
	}
	return models
}

const memberBudgetConfiguredAttr = "max_budget_in_team_configured"

func trackMemberBudgetConfigured(_ context.Context, d *schema.ResourceDiff, _ interface{}) error {
	raw := d.GetRawConfig()
	if raw == cty.NilVal || raw.IsNull() || !raw.IsKnown() {
		return nil
	}
	budget := raw.GetAttr("max_budget_in_team")
	if !budget.IsKnown() {
		return d.SetNewComputed(memberBudgetConfiguredAttr)
	}
	return d.SetNew(memberBudgetConfiguredAttr, !budget.IsNull())
}

// State written before the configured flag existed has no value for it. The
// first apply after the upgrade stores one, which changes nothing on the
// proxy, so it must not count as a changed setting and rewrite the members.
// An explicit 0 is the exception: that state cannot tell it from an omitted
// budget and refresh skips it, so the block is still written.
func recordsMemberBudgetConfigured(d *schema.ResourceData) bool {
	state := d.GetRawState()
	if state == cty.NilVal || state.IsNull() || !state.IsKnown() {
		return false
	}
	if !state.GetAttr(memberBudgetConfiguredAttr).IsNull() {
		return false
	}
	budget := configuredKeyFloat(d, "max_budget_in_team")
	return budget == nil || *budget != 0
}

func memberBudgetConfiguredChanged(d *schema.ResourceData) bool {
	return d.HasChange(memberBudgetConfiguredAttr) && !recordsMemberBudgetConfigured(d)
}

const memberSettingsInSyncAttr = "member_settings_in_sync"

// The resource has one settings block for all members, so state can only show
// one member's values. When members differ, this plans a change of its own so
// the drift is never hidden behind a member that still matches. State written
// before this attribute existed has no value for it until a refresh sets one,
// and planning one there would rewrite every member of an unchanged resource.
func planMemberSettingsInSync(_ context.Context, d *schema.ResourceDiff, _ interface{}) error {
	if state := d.GetRawState(); d.Id() != "" && !state.IsNull() && state.GetAttr(memberSettingsInSyncAttr).IsNull() {
		return nil
	}
	return d.SetNew(memberSettingsInSyncAttr, true)
}

func applyMemberBudget(d *schema.ResourceData, payload map[string]interface{}) {
	if budget := configuredKeyFloat(d, "max_budget_in_team"); budget != nil {
		payload["max_budget_in_team"] = *budget
	}
}

func applyMemberBudgetUpdate(d *schema.ResourceData, payload map[string]interface{}) {
	applyMemberBudget(d, payload)
	if _, set := payload["max_budget_in_team"]; !set && (d.HasChange("max_budget_in_team") || memberBudgetConfiguredChanged(d)) {
		payload["max_budget_in_team"] = nil
	}
}

func applyAddOnlySettings(d *schema.ResourceData, payload map[string]interface{}) {
	applyMemberBudget(d, payload)
	if v, ok := d.GetOk("budget_duration"); ok {
		payload["budget_duration"] = v.(string)
	}
	if v, ok := d.GetOk("allowed_models"); ok {
		payload["allowed_models"] = expandAllowedModels(v.([]interface{}))
	}
}

func applyLimits(d *schema.ResourceData, payload map[string]interface{}) {
	for _, key := range []string{"tpm_limit", "rpm_limit"} {
		if v, ok := d.GetOk(key); ok {
			payload[key] = v.(int)
		}
	}
}

func applyUpdateSettings(d *schema.ResourceData, payload map[string]interface{}) {
	applyAddOnlySettings(d, payload)
	applyMemberBudgetUpdate(d, payload)
	applyLimits(d, payload)
	for _, key := range []string{"tpm_limit", "rpm_limit", "budget_duration"} {
		if _, ok := d.GetOk(key); !ok && d.HasChange(key) {
			payload[key] = nil
		}
	}
	if _, ok := d.GetOk("allowed_models"); !ok && d.HasChange("allowed_models") {
		payload["allowed_models"] = []string{}
	}
}

func memberIdentity(member map[string]interface{}, payload map[string]interface{}) {
	if userID, ok := member["user_id"].(string); ok && userID != "" {
		payload["user_id"] = userID
	}
	if userEmail, ok := member["user_email"].(string); ok && userEmail != "" {
		payload["user_email"] = userEmail
	}
}

// tpm/rpm limits are only accepted by /team/member_update, not /team/member_add
func setMemberLimits(client *Client, d *schema.ResourceData, teamID string, members []map[string]interface{}) error {
	limits := map[string]interface{}{}
	applyLimits(d, limits)
	if len(limits) == 0 {
		return nil
	}
	for _, member := range members {
		updateData := map[string]interface{}{
			"team_id": teamID,
		}
		for k, v := range limits {
			updateData[k] = v
		}
		memberIdentity(member, updateData)

		log.Printf("[DEBUG] Set team member limits request payload: %+v", updateData)

		resp, err := MakeRequest(client, "POST", "/team/member_update", updateData)
		if err != nil {
			return fmt.Errorf("error setting team member limits: %v", err)
		}
		defer resp.Body.Close()

		if err := handleResponse(resp, "setting team member limits"); err != nil {
			return err
		}
	}
	return nil
}

func resourceLiteLLMTeamMemberAddCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	teamID := d.Get("team_id").(string)
	members := d.Get("member").(*schema.Set)

	// Convert members to the expected format
	membersList := make([]map[string]interface{}, 0, members.Len())
	for _, member := range members.List() {
		m := member.(map[string]interface{})
		memberData := map[string]interface{}{
			"role": m["role"].(string),
		}
		if userID, ok := m["user_id"].(string); ok && userID != "" {
			memberData["user_id"] = userID
		}
		if userEmail, ok := m["user_email"].(string); ok && userEmail != "" {
			memberData["user_email"] = userEmail
		}
		membersList = append(membersList, memberData)
	}

	memberData := map[string]interface{}{
		"member":  membersList,
		"team_id": teamID,
	}
	applyAddOnlySettings(d, memberData)

	log.Printf("[DEBUG] Create team members request payload: %+v", memberData)

	resp, err := MakeRequest(client, "POST", "/team/member_add", memberData)
	if err != nil {
		return fmt.Errorf("error adding team members: %v", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "adding team members"); err != nil {
		return err
	}

	d.SetId(teamID)

	if err := setMemberLimits(client, d, teamID, membersList); err != nil {
		return err
	}

	return readAfterMemberAdd(d, m, resourceLiteLLMTeamMemberAddRead)
}

func resourceLiteLLMTeamMemberAddRead(d *schema.ResourceData, m interface{}) error {
	roster, err := getTeamRoster(m.(*Client), d.Get("team_id").(string))
	if err != nil {
		return err
	}
	if roster == nil {
		log.Printf("[WARN] Team %s not found, removing its members from state", d.Id())
		d.SetId("")
		return nil
	}

	managed := map[string]bool{}
	for _, key := range []string{"max_budget_in_team", "tpm_limit", "rpm_limit", "budget_duration", "allowed_models"} {
		managed[key] = isManagedSetting(d, key)
	}
	managedValues := func(s teamMemberSettings) map[string]interface{} {
		values := map[string]interface{}{}
		for key, value := range map[string]interface{}{
			"max_budget_in_team": s.MaxBudget,
			"tpm_limit":          s.TPMLimit,
			"rpm_limit":          s.RPMLimit,
			"budget_duration":    s.BudgetDuration,
			"allowed_models":     append([]string{}, s.AllowedModels...),
		} {
			if managed[key] {
				values[key] = value
			}
		}
		return values
	}
	stateBudget := d.Get("max_budget_in_team").(float64)
	stateValues := managedValues(teamMemberSettings{
		MaxBudget:      &stateBudget,
		TPMLimit:       d.Get("tpm_limit").(int),
		RPMLimit:       d.Get("rpm_limit").(int),
		BudgetDuration: d.Get("budget_duration").(string),
		AllowedModels:  expandAllowedModels(d.Get("allowed_models").([]interface{})),
	})
	refreshed := stateValues
	var first map[string]interface{}
	inSync := true
	configured := d.Get("member").(*schema.Set).List()
	sort.Slice(configured, func(i, j int) bool {
		return getMemberKey(configured[i].(map[string]interface{})) < getMemberKey(configured[j].(map[string]interface{}))
	})
	present := make([]interface{}, 0, len(configured))
	settingsReported := true
	for _, raw := range configured {
		stateMember := raw.(map[string]interface{})
		userID, _ := stateMember["user_id"].(string)
		userEmail, _ := stateMember["user_email"].(string)
		member := roster.findMember(userID, userEmail)
		if member == nil {
			continue
		}
		present = append(present, map[string]interface{}{
			"user_id":    userID,
			"user_email": userEmail,
			"role":       member.Role,
		})
		settingsReported = settingsReported && roster.reportsSettingsFor(member)
		values := managedValues(roster.settingsFor(member))
		if first == nil {
			first = values
		}
		inSync = inSync && reflect.DeepEqual(values, first)
		if reflect.DeepEqual(refreshed, stateValues) {
			refreshed = values
		}
	}

	if err := d.Set("member", present); err != nil {
		return err
	}
	if !settingsReported {
		return nil
	}
	if err := d.Set(memberSettingsInSyncAttr, inSync); err != nil {
		return err
	}
	for key, value := range refreshed {
		if key == "max_budget_in_team" {
			if err := setMemberBudget(d, value.(*float64)); err != nil {
				return err
			}
			continue
		}
		if err := d.Set(key, value); err != nil {
			return err
		}
	}
	return nil
}

func resourceLiteLLMTeamMemberAddUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	teamID := d.Get("team_id").(string)

	o, n := d.GetChange("member")
	oldMembers := o.(*schema.Set)
	newMembers := n.(*schema.Set)

	// Create maps for easier lookup by user identifier
	oldMemberMap := make(map[string]map[string]interface{})
	newMemberMap := make(map[string]map[string]interface{})

	// Build old member map using user_id or user_email as key
	for _, member := range oldMembers.List() {
		m := member.(map[string]interface{})
		key := getMemberKey(m)
		if key != "" {
			oldMemberMap[key] = m
		}
	}

	// Build new member map using user_id or user_email as key
	for _, member := range newMembers.List() {
		m := member.(map[string]interface{})
		key := getMemberKey(m)
		if key != "" {
			newMemberMap[key] = m
		}
	}

	// Track which members have been updated to avoid duplicates
	updatedMembers := make(map[string]bool)

	// Check if any team-wide member setting has changed
	settingsChanged := d.HasChange("max_budget_in_team") || memberBudgetConfiguredChanged(d) || d.HasChange(memberSettingsInSyncAttr) || d.HasChange("tpm_limit") || d.HasChange("rpm_limit") ||
		d.HasChange("budget_duration") || d.HasChange("allowed_models")
	if settingsChanged {
		log.Printf("[DEBUG] Member settings changed, updating all existing members")

		// Update ALL existing members with the new settings
		for key, newMember := range newMemberMap {
			if _, exists := oldMemberMap[key]; exists {
				updateData := map[string]interface{}{
					"team_id": teamID,
					"role":    newMember["role"].(string),
				}
				applyUpdateSettings(d, updateData)
				memberIdentity(newMember, updateData)

				log.Printf("[DEBUG] Update team member settings request payload: %+v", updateData)

				resp, err := MakeRequest(client, "POST", "/team/member_update", updateData)
				if err != nil {
					return fmt.Errorf("error updating team member settings: %v", err)
				}
				defer resp.Body.Close()

				if err := handleResponse(resp, "updating team member settings"); err != nil {
					return err
				}

				// Mark this member as updated
				updatedMembers[key] = true
			}
		}
	}

	// Find members to delete (in old but not in new)
	for key, oldMember := range oldMemberMap {
		if _, exists := newMemberMap[key]; !exists {
			deleteData := map[string]interface{}{
				"team_id": teamID,
			}
			if userID, ok := oldMember["user_id"].(string); ok && userID != "" {
				deleteData["user_id"] = userID
			}
			if userEmail, ok := oldMember["user_email"].(string); ok && userEmail != "" {
				deleteData["user_email"] = userEmail
			}

			log.Printf("[DEBUG] Delete team member request payload: %+v", deleteData)

			resp, err := MakeRequest(client, "POST", "/team/member_delete", deleteData)
			if err != nil {
				return fmt.Errorf("error deleting team member: %v", err)
			}
			defer resp.Body.Close()

			if err := handleResponse(resp, "deleting team member"); err != nil {
				return err
			}
		}
	}

	// Find members to update (exist in both but with different attributes)
	// Skip members that were already updated due to budget change
	for key, newMember := range newMemberMap {
		if oldMember, exists := oldMemberMap[key]; exists {
			// Skip if already updated due to budget change
			if updatedMembers[key] {
				continue
			}

			// Check if member attributes have changed
			if memberAttributesChanged(oldMember, newMember) {
				updateData := map[string]interface{}{
					"team_id": teamID,
					"role":    newMember["role"].(string),
				}
				applyUpdateSettings(d, updateData)
				memberIdentity(newMember, updateData)

				log.Printf("[DEBUG] Update team member request payload: %+v", updateData)

				resp, err := MakeRequest(client, "POST", "/team/member_update", updateData)
				if err != nil {
					return fmt.Errorf("error updating team member: %v", err)
				}
				defer resp.Body.Close()

				if err := handleResponse(resp, "updating team member"); err != nil {
					return err
				}
			}
		}
	}

	// Find members to add (in new but not in old)
	var membersToAdd []map[string]interface{}
	for key, newMember := range newMemberMap {
		if _, exists := oldMemberMap[key]; !exists {
			memberData := map[string]interface{}{
				"role": newMember["role"].(string),
			}
			if userID, ok := newMember["user_id"].(string); ok && userID != "" {
				memberData["user_id"] = userID
			}
			if userEmail, ok := newMember["user_email"].(string); ok && userEmail != "" {
				memberData["user_email"] = userEmail
			}
			membersToAdd = append(membersToAdd, memberData)
		}
	}

	if len(membersToAdd) > 0 {
		memberData := map[string]interface{}{
			"member":  membersToAdd,
			"team_id": teamID,
		}
		applyAddOnlySettings(d, memberData)

		log.Printf("[DEBUG] Adding new team members request payload: %+v", memberData)

		resp, err := MakeRequest(client, "POST", "/team/member_add", memberData)
		if err != nil {
			return fmt.Errorf("error adding team members: %v", err)
		}
		defer resp.Body.Close()

		if err := handleResponse(resp, "adding team members"); err != nil {
			return err
		}

		if err := setMemberLimits(client, d, teamID, membersToAdd); err != nil {
			return err
		}
	}

	return resourceLiteLLMTeamMemberAddRead(d, m)
}

// getMemberKey returns a unique key for a member based on user_id or user_email
func getMemberKey(member map[string]interface{}) string {
	if userID, ok := member["user_id"].(string); ok && userID != "" {
		return "id:" + userID
	}
	if userEmail, ok := member["user_email"].(string); ok && userEmail != "" {
		return "email:" + userEmail
	}
	return ""
}

// memberAttributesChanged checks if member attributes have changed between old and new
func memberAttributesChanged(oldMember, newMember map[string]interface{}) bool {
	// Compare role
	oldRole, _ := oldMember["role"].(string)
	newRole, _ := newMember["role"].(string)
	if oldRole != newRole {
		return true
	}

	// Note: max_budget_in_team is handled at the resource level, not per member
	// so we don't need to compare it here

	return false
}

func resourceLiteLLMTeamMemberAddDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)
	teamID := d.Get("team_id").(string)
	members := d.Get("member").(*schema.Set)

	// Delete each member
	for _, member := range members.List() {
		m := member.(map[string]interface{})
		deleteData := map[string]interface{}{
			"team_id": teamID,
		}
		if userID, ok := m["user_id"].(string); ok && userID != "" {
			deleteData["user_id"] = userID
		}
		if userEmail, ok := m["user_email"].(string); ok && userEmail != "" {
			deleteData["user_email"] = userEmail
		}

		resp, err := MakeRequest(client, "POST", "/team/member_delete", deleteData)
		if err != nil {
			return fmt.Errorf("error deleting team member: %v", err)
		}
		defer resp.Body.Close()

		if err := handleTeamMemberDeleteResponse(resp); err != nil {
			return err
		}
	}

	d.SetId("")
	return nil
}
