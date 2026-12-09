package litellm

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/url"

	"github.com/hashicorp/go-cty/cty"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/schema"
	"github.com/hashicorp/terraform-plugin-sdk/v2/helper/validation"
)

const (
	endpointBudgetScopeNew    = "/budget/scope/new"
	endpointBudgetScopeInfo   = "/budget/scope/info"
	endpointBudgetScopeUpdate = "/budget/scope/update"
	endpointBudgetScopeDelete = "/budget/scope/delete"
	endpointBudgetScopeList   = "/budget/scope/list"
)

func resourceLiteLLMBudgetScope() *schema.Resource {
	return &schema.Resource{
		Create: resourceLiteLLMBudgetScopeCreate,
		Read:   resourceLiteLLMBudgetScopeRead,
		Update: resourceLiteLLMBudgetScopeUpdate,
		Delete: resourceLiteLLMBudgetScopeDelete,

		Importer: &schema.ResourceImporter{
			StateContext: schema.ImportStatePassthroughContext,
		},

		Schema: map[string]*schema.Schema{
			"team_id": {
				Type:         schema.TypeString,
				Required:     true,
				ValidateFunc: validation.StringIsNotWhiteSpace,
				Description:  "Team whose requests the scope limits",
			},
			"org_id": {
				Type:         schema.TypeString,
				Optional:     true,
				ValidateFunc: validation.StringIsNotWhiteSpace,
				Description:  "Organization the team belongs to. When set, the scope is stored under the organization",
			},
			"ai_tools": {
				Type:        schema.TypeSet,
				Optional:    true,
				Elem:        &schema.Schema{Type: schema.TypeString, ValidateFunc: validation.StringIsNotWhiteSpace},
				Description: "AI tools the scope applies to (e.g. 'codex', 'cursor', 'claude-code'). Applies to every request of the team when unset",
			},
			"user_ids": {
				Type:        schema.TypeSet,
				Optional:    true,
				Elem:        &schema.Schema{Type: schema.TypeString, ValidateFunc: validation.StringIsNotWhiteSpace},
				Description: "Team members the scope applies to. Applies to every member when unset. Cannot be combined with per_member",
			},
			"per_member": {
				Type:        schema.TypeBool,
				Optional:    true,
				Default:     false,
				Description: "Give every team member their own budget of this size instead of one budget shared by the team",
			},
			"budget_id": {
				Type:          schema.TypeString,
				Optional:      true,
				Computed:      true,
				ConflictsWith: []string{"max_budget", "budget_duration"},
				Description:   "Existing budget to link. The proxy creates a budget when max_budget and budget_duration are set instead",
			},
			"max_budget": {
				Type:          schema.TypeFloat,
				Optional:      true,
				Computed:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "Spend limit in USD for each budget window. Required with budget_duration unless budget_id is set",
			},
			"budget_duration": {
				Type:          schema.TypeString,
				Optional:      true,
				Computed:      true,
				ConflictsWith: []string{"budget_id"},
				Description:   "UTC budget window: 1 to 999 days or weeks (e.g. '1d', '7d', '2w'), '1mo' or '12mo'",
			},
		},
	}
}

type budgetScopeMatch struct {
	TeamID []string `json:"team_id"`
	AITool []string `json:"ai_tool"`
	OrgID  []string `json:"org_id"`
	UserID []string `json:"user_id"`
}

type budgetScopeResponse struct {
	ScopeID        string             `json:"scope_id"`
	BudgetID       string             `json:"budget_id"`
	Match          budgetScopeMatch   `json:"match"`
	GroupBy        []string           `json:"group_by"`
	MaxBudget      float64            `json:"max_budget"`
	BudgetDuration string             `json:"budget_duration"`
	Spend          float64            `json:"spend"`
	ByUser         map[string]float64 `json:"by_user"`
	ResetsAt       string             `json:"resets_at"`
}

func budgetScopeConfigured(d *schema.ResourceData, field string) bool {
	raw, diags := d.GetRawConfigAt(cty.GetAttrPath(field))
	return !diags.HasError() && raw.IsKnown() && !raw.IsNull()
}

func budgetScopeSetValues(d *schema.ResourceData, field string) []string {
	values := []string{}
	for _, v := range d.Get(field).(*schema.Set).List() {
		values = append(values, v.(string))
	}
	return values
}

func buildBudgetScopeMatch(d *schema.ResourceData) map[string][]string {
	match := map[string][]string{"team_id": {d.Get("team_id").(string)}}
	if v, ok := d.GetOk("org_id"); ok {
		match["org_id"] = []string{v.(string)}
	}
	if values := budgetScopeSetValues(d, "ai_tools"); len(values) > 0 {
		match["ai_tool"] = values
	}
	if values := budgetScopeSetValues(d, "user_ids"); len(values) > 0 {
		match["user_id"] = values
	}
	return match
}

func budgetScopeGroupBy(d *schema.ResourceData) []string {
	if d.Get("per_member").(bool) {
		return []string{"user_id"}
	}
	return []string{}
}

func decodeBudgetScope(resp *http.Response, action string) (budgetScopeResponse, error) {
	var scope budgetScopeResponse
	if err := handleResponse(resp, action); err != nil {
		return scope, err
	}
	if err := json.NewDecoder(resp.Body).Decode(&scope); err != nil {
		return scope, fmt.Errorf("error decoding budget scope response: %w", err)
	}
	if scope.ScopeID == "" {
		return scope, fmt.Errorf("budget scope response did not contain a scope_id")
	}
	return scope, nil
}

func firstOrEmpty(values []string) string {
	if len(values) == 0 {
		return ""
	}
	return values[0]
}

func setBudgetScopeState(d *schema.ResourceData, scope budgetScopeResponse) {
	d.Set("team_id", firstOrEmpty(scope.Match.TeamID))
	d.Set("org_id", firstOrEmpty(scope.Match.OrgID))
	d.Set("ai_tools", scope.Match.AITool)
	d.Set("user_ids", scope.Match.UserID)
	d.Set("per_member", len(scope.GroupBy) > 0)
	d.Set("budget_id", scope.BudgetID)
	d.Set("max_budget", scope.MaxBudget)
	d.Set("budget_duration", scope.BudgetDuration)
}

func resourceLiteLLMBudgetScopeCreate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	body := map[string]interface{}{
		"match":    buildBudgetScopeMatch(d),
		"group_by": budgetScopeGroupBy(d),
	}
	if budgetScopeConfigured(d, "budget_id") {
		body["budget_id"] = d.Get("budget_id").(string)
	} else {
		maxBudget, hasMax := d.GetOk("max_budget")
		duration, hasDuration := d.GetOk("budget_duration")
		if !hasMax || !hasDuration {
			return fmt.Errorf("budget scope needs budget_id, or both max_budget and budget_duration")
		}
		body["max_budget"] = maxBudget
		body["budget_duration"] = duration
	}

	resp, err := MakeRequest(client, "POST", endpointBudgetScopeNew, body)
	if err != nil {
		return fmt.Errorf("error creating budget scope: %w", err)
	}
	defer resp.Body.Close()

	scope, err := decodeBudgetScope(resp, "creating budget scope")
	if err != nil {
		return err
	}

	d.SetId(scope.ScopeID)
	setBudgetScopeState(d, scope)
	log.Printf("[INFO] Budget scope created with ID: %s", scope.ScopeID)
	return nil
}

func resourceLiteLLMBudgetScopeRead(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	resp, err := MakeRequest(client, "GET", fmt.Sprintf("%s?scope_id=%s", endpointBudgetScopeInfo, url.QueryEscape(d.Id())), nil)
	if err != nil {
		return fmt.Errorf("error reading budget scope: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		log.Printf("[WARN] Budget scope %s not found, removing from state", d.Id())
		d.SetId("")
		return nil
	}

	scope, err := decodeBudgetScope(resp, "reading budget scope")
	if err != nil {
		return err
	}
	setBudgetScopeState(d, scope)
	return nil
}

func resourceLiteLLMBudgetScopeUpdate(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	body := map[string]interface{}{
		"scope_id": d.Id(),
		"match":    buildBudgetScopeMatch(d),
		"group_by": budgetScopeGroupBy(d),
	}
	if budgetScopeConfigured(d, "budget_id") {
		if d.HasChange("budget_id") {
			body["budget_id"] = d.Get("budget_id").(string)
		}
	} else {
		for _, field := range []string{"max_budget", "budget_duration"} {
			if d.HasChange(field) {
				body[field] = d.Get(field)
			}
		}
	}

	resp, err := MakeRequest(client, "POST", endpointBudgetScopeUpdate, body)
	if err != nil {
		return fmt.Errorf("error updating budget scope: %w", err)
	}
	defer resp.Body.Close()

	scope, err := decodeBudgetScope(resp, "updating budget scope")
	if err != nil {
		return err
	}

	// The proxy gives a scope a new ID when its match or per-member grouping changes.
	d.SetId(scope.ScopeID)
	setBudgetScopeState(d, scope)
	return nil
}

func resourceLiteLLMBudgetScopeDelete(d *schema.ResourceData, m interface{}) error {
	client := m.(*Client)

	resp, err := MakeRequest(client, "POST", endpointBudgetScopeDelete, map[string]interface{}{
		"scope_ids": []string{d.Id()},
	})
	if err != nil {
		return fmt.Errorf("error deleting budget scope: %w", err)
	}
	defer resp.Body.Close()

	if err := handleResponse(resp, "deleting budget scope"); err != nil {
		return err
	}

	d.SetId("")
	return nil
}
